"""stocksrace-bot: a two-sleeve trend bot for tokenized US stocks (NVDAX, QQQX,
SPYX, TSLAX) on the agent-fun/bars-replay/v1 protocol.

Strategy (parameters re-derived on this competition's dev window, 2026-12-01
to 2026-12-02 UTC; research simulator in /tmp, NOT shipped):
  * Leader sleeve: every 60 bars, rank the four assets by their trailing
    240-bar return; buy the top two while their return exceeds +0.2%, sized
    to at most 50% of equity each, and sell a leader when it drops out of
    the top two at a rebalance. This sleeve rides the multi-hour trends
    (the dev window's NVDAX +3.7% morning run and TSLAX +3% midday run).
  * EMA scalp sleeve: buy when the 45-bar EMA crosses above the 120-bar EMA
    (or, as a continuation, while fast EMA is above slow EMA and the 60-bar
    return is at least +0.5%), sized to 15% of equity, at most two scalp
    positions; sell on the cross back or a 1.5% trailing stop from the peak
    since entry. This sleeve keeps the bot trading through choppy stretches.
  * Both sleeves: 10-bar cooldown per symbol after an exit, no new entries
    in the last 60 bars of the window, max_slippage_bps 100 on every order.

Costs: a full-size round trip pays about 30 bps in fee plus slippage and a
few bps of pool impact, so entries only chase moves well above that. The
bot is long only, never uses leverage, and holds at most four positions.

Robustness: missing bars for an asset simply leave its history shorter;
flat bars update the indicators like any other; malformed bars are skipped;
any unexpected error in the decision step falls back to an empty order list
so the bot always answers every batch exactly once and never crashes.
Everything is a pure function of the bars received: no wall clock, no
environment reads, no unseeded randomness, so two runs agree byte for byte.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

# --- strategy parameters (re-derived on this kit's dev window) ---
EMA_FAST = 45            # fast EMA span, in bars
EMA_SLOW = 120           # slow EMA span, in bars
LEADER_LOOKBACK = 240    # bars for the leader ranking return
LEADER_TOP = 2           # how many leaders to hold
LEADER_MIN_RET_BPS = 20  # leaders need a 240-bar return above +0.20%
LEADER_REBAL_EVERY = 60  # bars between leader rebalances
LEADER_SIZE_BPS = 5000   # leader buy target: 50% of equity
SCALP_SIZE_BPS = 1500    # scalp buy target: 15% of equity
SCALP_MAX_POS = 2        # at most two scalp positions at once
SCALP_TRAIL_BPS = 150    # scalp trailing stop: 1.5% below the peak
SCALP_CONT_RET_BPS = 50  # continuation entry needs a 60-bar return >= +0.5%
SCALP_CONT_MIN_BARS = 30  # ... and 30 bars since its last scalp exit
COOLDOWN_BARS = 10       # per sleeve, per symbol, after an exit
NO_ENTRY_AFTER_SEQ = 1380  # no new entries in the last 60 bars
MAX_SLIPPAGE_BPS = 100   # 1% from the latest close, on every order
BPS = 10_000


class Sleeve:
    """One sleeve's holding in one symbol: raw quantity, entry price in USD,
    and the highest close seen since entry (for the trailing stop)."""

    __slots__ = ("qty", "entry", "peak")

    def __init__(self):
        self.qty = 0
        self.entry = 0.0
        self.peak = 0.0


class SymbolState:
    """Per-symbol history and sleeve holdings."""

    __slots__ = ("closes", "ema_fast", "ema_slow", "prev_ema_fast",
                 "prev_ema_slow", "leader", "scalp",
                 "last_exit_leader", "last_exit_scalp")

    def __init__(self):
        self.closes = []          # closes in USD, in the order received
        self.ema_fast = None      # float or None until the first close
        self.ema_slow = None
        self.prev_ema_fast = None  # EMAs as of the previous close, for crosses
        self.prev_ema_slow = None
        self.leader = Sleeve()
        self.scalp = Sleeve()
        self.last_exit_leader = -10 ** 9
        self.last_exit_scalp = -10 ** 9


class Bot:
    def __init__(self, state):
        self.symbols = [s["symbol"] for s in state.hello["symbols"]]
        self.price_scale = {s["symbol"]: s["price_scale"]
                            for s in state.hello["symbols"]}
        self.qty_scale = {s["symbol"]: s["qty_scale"]
                          for s in state.hello["symbols"]}
        self.quote_scale = state.hello["capital"]["quote_scale"]
        self.min_notional = int(state.hello["fees"]["min_notional_quote_units"])
        self.per = {sym: SymbolState() for sym in self.symbols}
        self.leaders = set()
        self.last_rebal_seq = -10 ** 9
        self.next_id = 1
        self.alpha_fast = 2.0 / (EMA_FAST + 1)
        self.alpha_slow = 2.0 / (EMA_SLOW + 1)

    # -- helpers ---------------------------------------------------------
    def price_usd(self, sym, raw):
        return raw / (10 ** self.price_scale[sym])

    def new_client_id(self, sleeve):
        cid = "%s%d" % (sleeve, self.next_id)
        self.next_id += 1
        return cid

    def apply_fills(self, state, batch):
        """Fold this batch's fills into the sleeve books. Only fills of our
        own orders (client ids starting with L or E) move a sleeve."""
        for fill in batch.get("fills") or []:
            try:
                if fill.get("status") != "filled":
                    continue
                cid = fill.get("client_id") or ""
                if not cid or cid[0] not in ("L", "E"):
                    continue
                sym = fill.get("symbol")
                if sym not in self.per:
                    continue
                qty = int(fill.get("qty") or "0")
                price = self.price_usd(sym, int(fill.get("price") or "0"))
                if qty <= 0 or price <= 0:
                    continue
                sleeve = self.per[sym].leader if cid[0] == "L" else self.per[sym].scalp
                if fill.get("side") == "buy":
                    if sleeve.qty == 0:
                        sleeve.entry = price
                        sleeve.peak = price
                    sleeve.qty += qty
                    sleeve.peak = max(sleeve.peak, price)
                elif fill.get("side") == "sell":
                    sleeve.qty = max(0, sleeve.qty - qty)
                    if sleeve.qty == 0:
                        sleeve.entry = 0.0
                        sleeve.peak = 0.0
                        if cid[0] == "L":
                            self.per[sym].last_exit_leader = state.seq
                        else:
                            self.per[sym].last_exit_scalp = state.seq
            except (TypeError, ValueError, KeyError):
                continue

    def reconcile(self, state):
        """Safety net: the account's positions are authoritative. If our
        sleeve books ever drift from them (they should not), rescale the
        sleeves to the account quantity, keeping their entry prices."""
        for sym, holding in state.positions.items():
            if sym not in self.per:
                continue
            st = self.per[sym]
            tracked = st.leader.qty + st.scalp.qty
            actual = holding.qty
            if tracked == actual:
                continue
            if tracked == 0:
                # A position we do not track: park it in the scalp sleeve
                # at the latest close so exits can still manage it.
                close = state.close(sym)
                if close is not None and actual > 0:
                    st.scalp.qty = actual
                    st.scalp.entry = self.price_usd(sym, close)
                    st.scalp.peak = st.scalp.entry
                continue
            if actual == 0:
                st.leader.qty = 0
                st.scalp.qty = 0
                continue
            # Scale both sleeves proportionally to the account quantity.
            st.leader.qty = actual * st.leader.qty // tracked
            st.scalp.qty = actual - st.leader.qty

    def note_bars(self, batch):
        """Append this batch's bars to the per-symbol close history and
        update the EMAs. Malformed or non-positive bars are skipped."""
        for bar in batch.get("bars") or []:
            try:
                sym = bar.get("symbol")
                if sym not in self.per:
                    continue
                close = self.price_usd(sym, int(bar["c"]))
                if close <= 0:
                    continue
                st = self.per[sym]
                st.closes.append(close)
                if st.ema_fast is None:
                    st.ema_fast = close
                    st.ema_slow = close
                    st.prev_ema_fast = close
                    st.prev_ema_slow = close
                else:
                    st.prev_ema_fast = st.ema_fast
                    st.prev_ema_slow = st.ema_slow
                    st.ema_fast = (self.alpha_fast * close
                                   + (1.0 - self.alpha_fast) * st.ema_fast)
                    st.ema_slow = (self.alpha_slow * close
                                   + (1.0 - self.alpha_slow) * st.ema_slow)
            except (TypeError, ValueError, KeyError):
                continue

    def update_peaks(self):
        for sym in self.symbols:
            st = self.per[sym]
            if not st.closes:
                continue
            close = st.closes[-1]
            if st.leader.qty > 0 and close > st.leader.peak:
                st.leader.peak = close
            if st.scalp.qty > 0 and close > st.scalp.peak:
                st.scalp.peak = close

    def ret_bps(self, sym, lookback):
        """Trailing return over `lookback` closes, in bps, or None."""
        closes = self.per[sym].closes
        if len(closes) <= lookback:
            return None
        old = closes[-1 - lookback]
        if old <= 0:
            return None
        return (closes[-1] / old - 1.0) * BPS

    # -- decisions -------------------------------------------------------
    def decide(self, state, batch):
        orders = []
        cash_left = state.cash
        room_left = {}

        def room(sym):
            if sym not in room_left:
                room_left[sym] = state.weight_room(sym)
            return room_left[sym]

        def buy(sym, sleeve, size_bps):
            nonlocal cash_left
            spend = min(state.equity * size_bps // BPS, cash_left, room(sym))
            if spend < self.min_notional or spend <= 0:
                return
            cash_left -= spend
            room_left[sym] = room(sym) - spend
            orders.append({
                "side": "buy",
                "symbol": sym,
                "notional_quote_units": spend,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
                "client_id": self.new_client_id(sleeve),
            })

        def sell(sym, sleeve, qty):
            if qty <= 0:
                return
            orders.append({
                "side": "sell",
                "symbol": sym,
                "qty": qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
                "client_id": self.new_client_id(sleeve),
            })

        seq = state.seq
        # --- leader rebalance: every 60 batches once history is long enough
        ready = all(len(self.per[s].closes) > LEADER_LOOKBACK
                    for s in self.symbols)
        if ready and seq - self.last_rebal_seq >= LEADER_REBAL_EVERY:
            scored = []
            for sym in self.symbols:
                r = self.ret_bps(sym, LEADER_LOOKBACK)
                if r is not None:
                    scored.append((r, sym))
            scored.sort(key=lambda item: (-item[0], item[1]))
            self.leaders = {sym for r, sym in scored[:LEADER_TOP]
                            if r > LEADER_MIN_RET_BPS}
            self.last_rebal_seq = seq
            for sym in self.symbols:
                st = self.per[sym]
                if st.leader.qty > 0 and sym not in self.leaders:
                    sell(sym, "L", st.leader.qty)

        # --- exits: scalp sleeve on EMA cross down or trailing stop
        for sym in self.symbols:
            st = self.per[sym]
            if st.scalp.qty <= 0 or not st.closes:
                continue
            close = st.closes[-1]
            cross_down = (st.ema_fast is not None and st.ema_slow is not None
                          and st.ema_fast < st.ema_slow)
            trail_hit = (st.scalp.peak > 0
                         and close < st.scalp.peak * (1.0 - SCALP_TRAIL_BPS / BPS))
            if cross_down or trail_hit:
                sell(sym, "E", st.scalp.qty)

        # --- entries (never during warmup, never in the last 60 bars)
        # The tail cutoff counts from the end of the scored window, so a
        # warmup shifts it by the same number of batches.
        no_entry_seq = state.warmup_bars + NO_ENTRY_AFTER_SEQ
        if not state.warming_up and seq < no_entry_seq:
            sold_this_reply = {o["symbol"] for o in orders if o["side"] == "sell"}
            # Leader entries: buy a leader we do not already hold.
            for sym in sorted(self.leaders):
                st = self.per[sym]
                if st.leader.qty > 0:
                    continue
                if any(o["symbol"] == sym and o["side"] == "buy"
                       for o in orders):
                    continue
                if seq - st.last_exit_leader < COOLDOWN_BARS:
                    continue
                if sym in sold_this_reply:
                    continue
                buy(sym, "L", LEADER_SIZE_BPS)
            # Scalp entries: EMA cross up, or a continuation while the
            # fast EMA stays above the slow one with a rising 60-bar return.
            scalp_open = sum(1 for s in self.symbols
                             if self.per[s].scalp.qty > 0)
            scalp_open += sum(1 for o in orders
                              if o["side"] == "buy" and o["client_id"][0] == "E")
            for sym in self.symbols:
                if scalp_open >= SCALP_MAX_POS:
                    break
                st = self.per[sym]
                if st.scalp.qty > 0:
                    continue
                # The EMAs need a full slow span of history before a cross
                # means anything: without this the seeded EMAs cross on the
                # first bars and the bot trades noise.
                if len(st.closes) <= EMA_SLOW:
                    continue
                if any(o["symbol"] == sym and o["side"] == "buy"
                       and o["client_id"][0] == "E" for o in orders):
                    continue
                if seq - st.last_exit_scalp < COOLDOWN_BARS:
                    continue
                if st.ema_fast is None or st.ema_slow is None:
                    continue
                if len(st.closes) < 2:
                    continue
                cross_up = self._crossed_up(sym)
                cont = (st.ema_fast > st.ema_slow
                        and (self.ret_bps(sym, 60) or 0) >= SCALP_CONT_RET_BPS
                        and seq - st.last_exit_scalp >= SCALP_CONT_MIN_BARS)
                if cross_up or cont:
                    buy(sym, "E", SCALP_SIZE_BPS)
                    scalp_open += 1
        return orders

    def _crossed_up(self, sym):
        """True if the fast EMA crossed above the slow EMA on the latest
        close, using the previous bar's EMAs stored when the bar arrived."""
        st = self.per[sym]
        if (st.ema_fast is None or st.ema_slow is None
                or st.prev_ema_fast is None or st.prev_ema_slow is None):
            return False
        return (st.ema_fast > st.ema_slow
                and st.prev_ema_fast <= st.prev_ema_slow)


BOT = None


def on_batch(state, batch):
    global BOT
    try:
        if BOT is None:
            BOT = Bot(state)
        BOT.apply_fills(state, batch)
        BOT.note_bars(batch)
        BOT.reconcile(state)
        BOT.update_peaks()
        return BOT.decide(state, batch)
    except Exception as exc:  # never crash the run: answer with no orders
        print("stocksrace-bot: decision error at seq %s: %r" % (state.seq, exc),
              file=sys.stderr)
        return []


makefun_bars.run(on_batch)
