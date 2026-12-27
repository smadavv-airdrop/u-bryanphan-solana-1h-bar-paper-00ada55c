// Solana 1H Bar Paper Sprint — hourly regime-switched bot for the seven-symbol
// bars-replay universe (SOL, WETH, WIF, POPCAT, FARTCOIN, RAY, JITOSOL).
//
// The account trades four equal 25% slots with two engines that share them:
//
// 1. Dip reversion (risk-off default). Each symbol carries a z-score: how far the
//    latest close sits from its 24-bar mean, scaled by the stdev of hourly
//    returns. A symbol stretched below its mean (z <= Z_THR) that has stopped
//    falling (the last bar closed up) is bought at the next open with 25% of
//    equity, up to four open positions. It leaves on a +5% take profit, a -5%
//    stop loss, or a z-score back at +1. A sold symbol cools down for four bars
//    so a falling knife is not re-bought.
//
// 2. Momentum rotation (only while the whole market trends up). When the
//    universe's average 24-bar return is above +2% and the universe's price
//    index sits more than 1% above its 48-bar mean, the bot goes risk-on and
//    buys the strongest symbols: a 24-bar return of at least +4% and a close
//    above its 24-bar mean. A leader is ridden until its 24-bar return turns
//    negative, a trailing stop 8% under its peak close is hit, or it has fallen
//    out of the top four for six bars. The regime flips back to risk-off once
//    the average 24-bar return is negative or the index drops more than 1%
//    below its 48-bar mean.
//
// Near the end of the window a small safety net tops the fill count up to the
// competition's minimum with tiny 3% round trips when the signals fell short.

import { runBars, type BarsState, type Batch, type OrderInput } from './vendor/makefun-bars.ts';

const Z_LEN = 24;
const Z_THR = -2.6;
const Z_EXIT = 1.0;
const TP = 0.05;
const SL = 0.05;
const COOLDOWN = 4;
const MAX_POS = 4;
const MAX_MICRO = 4;
const MIN_FILLS = 10;
const SAFE_OFFSET = 45;
const MICRO_PCT = 3n;
const BUY_SLIP = 500;
const SELL_SLIP = 10_000;
const WEIGHT_PCT = 25n;

const MOM_LEN = 24;
const MOM_ENTRY = 0.04;
const MOM_TRAIL = 0.08;
const MOM_MIN_HOLD = 6;
const ROTATE_RANK = 4;
const TREND_LEN = 48;
const TREND_HI = 1.01;
const TREND_LO = 0.99;
const RISK_ON = 0.02;
const RISK_OFF = 0.0;

const closes = new Map<string, number[]>();
const coolUntil = new Map<string, number>();
const micro = new Set<string>();
const mom = new Map<string, { entrySeq: number; peak: bigint }>();
const indexHist: number[] = [];
let riskOn = false;
let fills = 0;

/** z of the latest close against the mean and return-volatility of the last Z_LEN bars. */
function zscore(hist: readonly number[]): number | null {
  if (hist.length < Z_LEN + 1) return null;
  const w = hist.slice(-Z_LEN);
  let mean = 0;
  for (const x of w) mean += x;
  mean /= w.length;
  if (!(mean > 0)) return null;
  let acc = 0;
  for (let i = 1; i < w.length; i++) {
    const r = w[i]! / w[i - 1]! - 1;
    acc += r * r;
  }
  const sd = Math.sqrt(acc / (w.length - 1));
  if (!(sd > 0)) return null;
  return (w[w.length - 1]! - mean) / (mean * sd);
}

/** Return over the last `len` bars, or null while the history is too short. */
function ret(hist: readonly number[], len: number): number | null {
  if (len < 1 || hist.length < len + 1) return null;
  const a = hist[hist.length - 1 - len]!;
  if (!(a > 0)) return null;
  return hist[hist.length - 1]! / a - 1;
}

/** Mean of the last `len` closes, or null while the history is too short. */
function sma(hist: readonly number[], len: number): number | null {
  if (len < 1 || hist.length < len) return null;
  let s = 0;
  for (let i = hist.length - len; i < hist.length; i++) s += hist[i]!;
  return s / len;
}

/** Whether an open dip position has reached one of its three exits. */
function shouldExit(r: number, z: number | null): boolean {
  if (r >= TP || r <= -SL) return true;
  return z !== null && z >= Z_EXIT;
}

/** Whether a stretched symbol has turned: the latest bar closed above the one before it. */
function turned(hist: readonly number[]): boolean {
  if (hist.length < 2) return false;
  return hist[hist.length - 1]! > hist[hist.length - 2]!;
}

/** The universe's price index: the mean of each symbol's close relative to its first close. */
function indexLevel(symbols: readonly string[]): number | null {
  let acc = 0;
  let n = 0;
  for (const sym of symbols) {
    const h = closes.get(sym) ?? [];
    if (h.length === 0 || !(h[0]! > 0)) continue;
    acc += h[h.length - 1]! / h[0]!;
    n += 1;
  }
  return n >= 3 ? acc / n : null;
}

/** Average 24-bar return of the universe, or null while any symbol is still short of history. */
function indexMomentum(symbols: readonly string[]): number | null {
  let acc = 0;
  let n = 0;
  for (const sym of symbols) {
    const r = ret(closes.get(sym) ?? [], MOM_LEN);
    if (r === null) continue;
    acc += r;
    n += 1;
  }
  return n >= 3 && n === symbols.length ? acc / n : null;
}

/** Rank (1 = strongest) of a symbol's 24-bar return among the universe. */
function momentumRank(symbols: readonly string[], sym: string): number {
  const mine = ret(closes.get(sym) ?? [], MOM_LEN) ?? -Infinity;
  let better = 0;
  for (const s of symbols) {
    if (s === sym) continue;
    const r = ret(closes.get(s) ?? [], MOM_LEN);
    if (r !== null && r > mine) better += 1;
  }
  return better + 1;
}

/** Fold the batch in: record closes and the fills it carries. */
function absorb(batch: Batch): void {
  for (const b of batch.bars) {
    const arr = closes.get(b.symbol) ?? [];
    arr.push(Number(b.c));
    closes.set(b.symbol, arr);
  }
  for (const f of batch.fills) {
    if (f.status !== 'filled') continue;
    fills += 1;
    if (f.side === 'buy') {
      coolUntil.delete(f.symbol);
    } else {
      coolUntil.set(f.symbol, batch.seq + COOLDOWN);
      micro.delete(f.symbol);
      mom.delete(f.symbol);
    }
  }
}

await runBars({
  onBatch(state: BarsState, batch: Batch): OrderInput[] {
    absorb(batch);

    const symbols = state.hello.symbols.map((s) => s.symbol);
    const level = indexLevel(symbols);
    if (level !== null) indexHist.push(level);
    if (state.warmingUp) return [];

    const orders: OrderInput[] = [];
    const sold = new Set<string>();
    const maxPos = Math.min(MAX_POS, state.hello.caps.max_open_positions);
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);

    // Drop momentum bookkeeping for positions that no longer exist (a rejected buy).
    for (const sym of [...mom.keys()]) if (!state.positions.has(sym)) mom.delete(sym);

    // 1. exits: dip targets, or a momentum leader that broke its trend
    for (const [sym, pos] of state.positions) {
      if (micro.has(sym)) continue;
      const px = state.close(sym);
      if (px === null) continue;
      const val = state.value(sym, pos.qty, px);
      const r = pos.cost > 0n ? Number(val) / Number(pos.cost) - 1 : 0;
      const hist = closes.get(sym) ?? [];
      const m = mom.get(sym);
      let exit = false;
      if (m !== undefined) {
        if (px > m.peak) m.peak = px;
        const now = ret(hist, MOM_LEN);
        const broken = now === null || now <= 0 || px * 100n <= m.peak * BigInt(Math.round((1 - MOM_TRAIL) * 100));
        const lagging = batch.seq - m.entrySeq >= MOM_MIN_HOLD && momentumRank(symbols, sym) > ROTATE_RANK;
        exit = broken || lagging;
      } else {
        exit = shouldExit(r, zscore(hist));
      }
      if (exit) {
        orders.push({ side: 'sell', symbol: sym, qty: pos.qty, max_slippage_bps: SELL_SLIP });
        sold.add(sym);
      }
    }

    // 2. safety net: top the fill count up to MIN_FILLS with tiny round trips
    const offset = batch.seq - state.warmupBars;
    if (offset >= SAFE_OFFSET) {
      const openMicro = [...micro].filter((s) => state.positions.has(s));
      if (openMicro.length > 0) {
        for (const sym of openMicro) {
          const pos = state.positions.get(sym);
          if (pos === undefined) continue;
          orders.push({ side: 'sell', symbol: sym, qty: pos.qty, max_slippage_bps: SELL_SLIP });
          sold.add(sym);
        }
      } else if (fills < MIN_FILLS) {
        const need = MIN_FILLS - fills;
        const slots = state.hello.caps.max_open_positions - state.positions.size;
        const room = Math.min(Math.ceil(need / 2), slots, MAX_MICRO);
        let budget = (state.equity * MICRO_PCT) / 100n;
        const headroom = state.cash - minNotional;
        if (headroom < budget) budget = headroom;
        if (room > 0 && budget >= minNotional) {
          const picks = symbols
            .filter((s) => !state.positions.has(s) && !sold.has(s) && state.close(s) !== null)
            .slice(0, room);
          for (const sym of picks) {
            orders.push({ side: 'buy', symbol: sym, notional_quote_units: budget, max_slippage_bps: BUY_SLIP });
            micro.add(sym);
          }
        }
      }
    }

    // 3. regime: universe momentum above +2% and the index above its 48-bar mean
    const im = indexMomentum(symbols);
    if (im !== null) {
      const trend = sma(indexHist, Math.min(TREND_LEN, indexHist.length));
      const rising = im > RISK_ON && trend !== null && level !== null && level > trend * TREND_HI;
      const falling = im < RISK_OFF || (trend !== null && level !== null && level < trend * TREND_LO);
      if (rising) riskOn = true;
      else if (falling) riskOn = false;
    }

    const pendingBuys = orders.filter((o) => o.side === 'buy').length;
    let slots = Math.max(0, maxPos - state.positions.size - pendingBuys);
    const notional = (state.equity * WEIGHT_PCT) / 100n;
    let spend = 0n;

    // 3a. risk-on: buy the strongest symbols while the whole market rises
    if (riskOn && slots > 0) {
      const leaders: { sym: string; m: number }[] = [];
      for (const sym of symbols) {
        if (state.positions.has(sym) || sold.has(sym)) continue;
        if ((coolUntil.get(sym) ?? -1) > batch.seq) continue;
        const hist = closes.get(sym) ?? [];
        const m = ret(hist, MOM_LEN);
        const avg = sma(hist, MOM_LEN);
        if (m === null || avg === null) continue;
        if (m < MOM_ENTRY || hist[hist.length - 1]! <= avg) continue;
        leaders.push({ sym, m });
      }
      leaders.sort((a, b) => (a.m !== b.m ? b.m - a.m : a.sym < b.sym ? -1 : 1));
      for (const l of leaders.slice(0, slots)) {
        if (notional < minNotional || spend + notional > state.cash) break;
        orders.push({ side: 'buy', symbol: l.sym, notional_quote_units: notional, max_slippage_bps: BUY_SLIP });
        mom.set(l.sym, { entrySeq: batch.seq, peak: state.close(l.sym) ?? 0n });
        spend += notional;
        slots -= 1;
      }
    }

    // 3b. dip entries: the most stretched symbols below their mean that have turned up
    const cands: { sym: string; z: number }[] = [];
    for (const sym of symbols) {
      if (state.positions.has(sym) || sold.has(sym)) continue;
      if ((coolUntil.get(sym) ?? -1) > batch.seq) continue;
      const hist = closes.get(sym) ?? [];
      const z = zscore(hist);
      if (z !== null && z <= Z_THR && turned(hist)) cands.push({ sym, z });
    }
    cands.sort((a, b) => (a.z !== b.z ? a.z - b.z : a.sym < b.sym ? -1 : 1));
    for (const c of cands.slice(0, slots)) {
      if (notional < minNotional || spend + notional > state.cash) break;
      orders.push({ side: 'buy', symbol: c.sym, notional_quote_units: notional, max_slippage_bps: BUY_SLIP });
      spend += notional;
    }

    return orders;
  },
});
