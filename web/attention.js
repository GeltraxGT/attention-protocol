"use strict";
/*
 * Attention Protocol demo — in-browser simulation with synthetic signals.
 * Mirrors the core rules in CONTRACT.md:
 *   raw attention 0 if invisible, else (focused ? 1.0 : 0.35)
 *     + min(dwell,30)/30*0.5 + min(interactions,20)/20*0.5
 *   EMA alpha 0.35 (first signal sets it); effective score = EMA * trust
 *   fraud tick: trust *= 0.6 (floor 0.05); clean tick: trust += 0.02 (cap 1)
 *   allocator: 25% fairness floor split equally among active flows,
 *     remainder proportional to score, per-flow cap 60%, per-owner cap 80%,
 *     deterministic integer rounding, ties broken by flow id.
 */
(function () {
  var CAPACITY = 1000;
  var FLOOR_FRACTION = 0.25;
  var MAX_SHARE = 0.6;
  var MAX_OWNER_SHARE = 0.8;
  var ALPHA = 0.35;
  var TICK_MS = 900;

  var FLOW_DEFS = [
    { id: "video",   name: "Focused video",     kind: "Video call tab · owner: you",
      color: "#b45309", visible: true,  baseInteractions: 2 },
    { id: "article", name: "Visible article",   kind: "Long-read tab · owner: reader app",
      color: "#38618c", visible: true,  baseInteractions: 2 },
    { id: "chat",    name: "Chat sync",         kind: "Messaging tab · owner: messenger",
      color: "#5b7553", visible: true,  baseInteractions: 4 },
    { id: "coupon",  name: "Coupon pop-up tab", kind: "Ad tab · owner: ad network",
      color: "#9b2c2c", visible: true,  baseInteractions: 3 },
    { id: "backup",  name: "Photo backup",      kind: "Background upload · owner: system",
      color: "#6d597a", visible: false, baseInteractions: 0 },
    { id: "update",  name: "Software update",   kind: "Background download · owner: system",
      color: "#555555", visible: false, baseInteractions: 0 }
  ];
  var OWNER = { video: "you", article: "reader app", chat: "messenger",
                coupon: "ad network", backup: "system", update: "system" };

  var state = null;
  var timer = null;
  var els = {};

  function freshState() {
    var flows = {};
    FLOW_DEFS.forEach(function (def) {
      flows[def.id] = {
        def: def, visible: def.visible, dwell: 0, ema: null, trust: 1.0,
        flags: {}, prev: null, score: 0, raw: 0, alloc: 0, floorAlloc: 0,
        signal: null, flaggedThisTick: false, newFlags: []
      };
    });
    return { tick: 0, focusedId: "video", fraudOn: false, playing: true,
             flows: flows, ghost: true };
  }

  function makeSignal(flow) {
    var isFocused = state.focusedId === flow.def.id;
    if (state.fraudOn && flow.def.id === "coupon") {
      /* Faking: claims focus and a burst of interaction while invisible,
         and invents dwell that could not have elapsed. */
      return { visible: false, focused: true, interactions: 50,
               dwell: 25 };
    }
    var visible = isFocused ? true : flow.visible;
    /* dwell_s is dwell within this tick: an honest one-second tick can
       report at most ~1s (the fraud rule flags dwell beyond elapsed+1). */
    var dwell = visible ? 1 : 0;
    var interactions = 0;
    if (visible) interactions = isFocused ? 6 : Math.max(1, flow.def.baseInteractions);
    return { visible: visible, focused: isFocused,
             interactions: interactions, dwell: dwell };
  }

  function fraudFlags(flow, sig) {
    var flags = [];
    var prev = flow.prev;
    var elapsed = prev ? Math.max(1, state.tick - prev.tick) : 1;
    if (sig.interactions > 0 && !sig.visible) flags.push("invisible_interaction");
    if (sig.focused && !sig.visible) flags.push("focused_invisible");
    if (prev && sig.dwell > elapsed + 1.0) flags.push("dwell_exceeds_elapsed");
    if (sig.interactions > 30 * elapsed) flags.push("superhuman_interaction_rate");
    return flags;
  }

  function rawAttention(sig) {
    if (!sig.visible) return 0;
    return (sig.focused ? 1.0 : 0.35)
      + Math.min(sig.dwell, 30) / 30 * 0.5
      + Math.min(sig.interactions, 20) / 20 * 0.5;
  }

  function allocate() {
    var ids = FLOW_DEFS.map(function (d) { return d.id; });
    var floorEach = FLOOR_FRACTION * CAPACITY / ids.length;
    var alloc = {};
    ids.forEach(function (id) {
      alloc[id] = floorEach;
      state.flows[id].floorAlloc = floorEach;
    });
    var remaining = CAPACITY - FLOOR_FRACTION * CAPACITY;
    var flowCap = Math.ceil(MAX_SHARE * CAPACITY);
    var ownerCap = Math.ceil(MAX_OWNER_SHARE * CAPACITY);

    function ownerTotal(owner) {
      return ids.reduce(function (sum, id) {
        return OWNER[id] === owner ? sum + alloc[id] : sum;
      }, 0);
    }

    /* Water-filling: distribute the remainder in proportion to score,
       stopping at per-flow / per-owner caps and redistributing excess. */
    var guard = 0;
    while (remaining > 1e-9 && guard++ < 100) {
      var eligible = ids.filter(function (id) {
        return alloc[id] < flowCap - 1e-9 && ownerTotal(OWNER[id]) < ownerCap - 1e-9;
      });
      if (!eligible.length) break;
      var weights = {};
      var totalWeight = 0;
      eligible.forEach(function (id) {
        weights[id] = Math.max(state.flows[id].score, 0);
        totalWeight += weights[id];
      });
      if (totalWeight <= 0) {
        eligible.forEach(function (id) { weights[id] = 1; });
        totalWeight = eligible.length;
      }
      var proposed = {};
      eligible.forEach(function (id) {
        proposed[id] = remaining * weights[id] / totalWeight;
      });
      /* Largest fraction of the proposal that respects every cap. */
      var t = 1;
      eligible.forEach(function (id) {
        if (proposed[id] > 0) {
          t = Math.min(t, (flowCap - alloc[id]) / proposed[id]);
        }
      });
      var owners = {};
      eligible.forEach(function (id) { owners[OWNER[id]] = true; });
      Object.keys(owners).forEach(function (owner) {
        var ownerProposed = eligible.reduce(function (sum, id) {
          return OWNER[id] === owner ? sum + proposed[id] : sum;
        }, 0);
        if (ownerProposed > 0) {
          t = Math.min(t, (ownerCap - ownerTotal(owner)) / ownerProposed);
        }
      });
      if (t <= 0) break;
      var spent = 0;
      eligible.forEach(function (id) {
        var add = proposed[id] * t;
        alloc[id] += add;
        spent += add;
      });
      remaining -= spent;
      if (t >= 1) break;
    }

    /* Deterministic integer rounding: largest remainder, ties by flow id. */
    var result = {};
    var assigned = 0;
    ids.forEach(function (id) {
      result[id] = Math.floor(alloc[id]);
      assigned += result[id];
    });
    var leftover = CAPACITY - assigned;
    var order = ids.slice().sort(function (a, b) {
      var ra = alloc[a] - Math.floor(alloc[a]);
      var rb = alloc[b] - Math.floor(alloc[b]);
      if (rb !== ra) return rb - ra;
      return a < b ? -1 : 1;
    });
    for (var i = 0; i < order.length && leftover > 0; i++) {
      if (result[order[i]] < flowCap) { result[order[i]] += 1; leftover -= 1; }
    }
    ids.forEach(function (id) { state.flows[id].alloc = result[id]; });
  }

  function tick() {
    state.tick += 1;
    FLOW_DEFS.forEach(function (def) {
      var flow = state.flows[def.id];
      var sig = makeSignal(flow);
      sig.tick = state.tick;
      var flags = fraudFlags(flow, sig);
      flow.newFlags = flags;
      flow.flaggedThisTick = flags.length > 0;
      flags.forEach(function (f) { flow.flags[f] = true; });
      if (flow.flaggedThisTick) {
        flow.trust = Math.max(0.05, flow.trust * 0.6);
      } else {
        flow.trust = Math.min(1.0, flow.trust + 0.02);
      }
      flow.raw = rawAttention(sig);
      flow.ema = flow.ema === null ? flow.raw
        : ALPHA * flow.raw + (1 - ALPHA) * flow.ema;
      flow.score = flow.ema * flow.trust;
      flow.dwell = sig.visible ? sig.dwell : flow.dwell;
      if (!(state.fraudOn && def.id === "coupon")) flow.visible = sig.visible;
      flow.signal = sig;
      flow.prev = sig;
    });
    allocate();
    render();
  }

  function statusFor(flow) {
    var sig = flow.signal;
    if (flow.flaggedThisTick) {
      return { badge: "Flagged", badgeClass: "badge badge-flag",
        status: "Flagged — faking attention signals",
        detail: "It claims focus and interactions while invisible. Trust is " +
          "multiplied by 0.6 each flagged tick, so its effective score " +
          "collapses and its share shrinks toward the fairness floor." };
    }
    if (state.focusedId === flow.def.id) {
      return { badge: "In spotlight", badgeClass: "badge badge-spot",
        status: "Focused and visible — earning priority",
        detail: "Highest attention score on the link; share still capped at 60%." };
    }
    if (sig && sig.visible) {
      return { badge: "Visible", badgeClass: "badge",
        status: "Visible but unfocused — yielding some bandwidth",
        detail: "Earns a smaller score from visibility, dwell and occasional interaction." };
    }
    return { badge: "Background", badgeClass: "badge",
      status: "Background — yielding, protected by the fairness floor",
      detail: "Attention score is zero, yet the floor guarantees a share. " +
        "It yields the rest, never everything." };
  }

  function buildCards() {
    var grid = document.getElementById("flow-grid");
    var stacked = document.getElementById("stacked-bar");
    grid.innerHTML = "";
    stacked.innerHTML = "";
    FLOW_DEFS.forEach(function (def, index) {
      var card = document.createElement("article");
      card.className = "flow-card";
      card.id = "card-" + def.id;
      card.style.setProperty("--seg", def.color);
      card.innerHTML =
        '<div class="flow-top"><div>' +
          '<h3 class="flow-name"></h3><p class="flow-kind"></p></div>' +
          '<span class="badge"></span></div>' +
        '<p class="status"></p><p class="status-detail"></p>' +
        '<div class="alloc-numbers"><span class="alloc-units"></span>' +
          '<span class="alloc-pct"></span></div>' +
        '<div class="bar-wrap"><div class="bar-track" role="img">' +
          '<div class="bar-floor"></div><div class="bar-earned"></div></div>' +
          '<div class="ghost-marker" aria-hidden="true"></div></div>' +
        '<p class="bar-caption"></p>' +
        '<dl class="signals">' +
          '<dt>Attention score</dt><dd class="sig-score"></dd>' +
          '<dt>Trust</dt><dd class="sig-trust"></dd>' +
          '<dt>Signal</dt><dd class="sig-signal"></dd>' +
          '<dt>Dwell this tick / interactions</dt><dd class="sig-dwell"></dd>' +
        '</dl>' +
        '<p class="flags" hidden></p>' +
        '<button type="button" class="focus-btn"></button>';
      card.querySelector(".flow-name").textContent = def.name;
      card.querySelector(".flow-kind").textContent = def.kind;
      var btn = card.querySelector(".focus-btn");
      btn.textContent = "Focus this flow (key " + (index + 1) + ")";
      btn.setAttribute("aria-label",
        "Focus " + def.name + " (keyboard shortcut " + (index + 1) + ")");
      btn.addEventListener("click", function () { focusFlow(def.id); });
      grid.appendChild(card);

      var seg = document.createElement("div");
      seg.className = "stacked-seg";
      seg.id = "seg-" + def.id;
      seg.style.background = def.color;
      stacked.appendChild(seg);
    });
  }

  function render() {
    document.getElementById("tick-count").textContent = String(state.tick);
    var equalShare = Math.round(CAPACITY / FLOW_DEFS.length);
    var summaryParts = [];
    FLOW_DEFS.forEach(function (def) {
      var flow = state.flows[def.id];
      var card = document.getElementById("card-" + def.id);
      var pct = flow.alloc / CAPACITY * 100;
      var st = statusFor(flow);
      card.classList.toggle("is-focused", state.focusedId === def.id && !flow.flaggedThisTick);
      card.classList.toggle("is-background",
        !(flow.signal && flow.signal.visible) && !flow.flaggedThisTick);
      card.classList.toggle("is-flagged", flow.flaggedThisTick);
      var badge = card.querySelector(".badge");
      badge.textContent = st.badge;
      badge.className = st.badgeClass;
      card.querySelector(".status").textContent = st.status;
      card.querySelector(".status-detail").textContent = st.detail;
      card.querySelector(".alloc-units").textContent = flow.alloc + " units";
      card.querySelector(".alloc-pct").textContent =
        pct.toFixed(1) + "% of the link this tick";
      var floorPct = flow.floorAlloc / CAPACITY * 100;
      card.querySelector(".bar-floor").style.width = floorPct + "%";
      var earned = card.querySelector(".bar-earned");
      earned.style.left = floorPct + "%";
      earned.style.width = Math.max(0, pct - floorPct) + "%";
      var track = card.querySelector(".bar-track");
      track.setAttribute("aria-label",
        def.name + " allocation bar: " + flow.alloc + " of " + CAPACITY +
        " units (" + pct.toFixed(1) + "%), including about " +
        Math.round(flow.floorAlloc) + " units of fairness floor");
      var ghost = card.querySelector(".ghost-marker");
      ghost.style.left = (equalShare / CAPACITY * 100) + "%";
      ghost.style.display = state.ghost ? "" : "none";
      card.querySelector(".bar-caption").textContent =
        "Hatched: fairness floor ≈ " + Math.round(flow.floorAlloc) +
        " units (25% of capacity split equally). Solid: earned by attention" +
        (state.ghost ? ". Dashed marker: equal share would be " + equalShare + " units." : ".");
      card.querySelector(".sig-score").textContent =
        flow.score.toFixed(2) + " (EMA " + flow.ema.toFixed(2) + " × trust)";
      card.querySelector(".sig-trust").textContent =
        Math.round(flow.trust * 100) + "%";
      var sig = flow.signal;
      card.querySelector(".sig-signal").textContent = sig
        ? (sig.visible ? "visible" : "invisible") + ", " +
          (sig.focused ? "focused" : "unfocused")
        : "—";
      card.querySelector(".sig-dwell").textContent = sig
        ? sig.dwell + "s / " + sig.interactions
        : "—";
      var flagsEl = card.querySelector(".flags");
      var flagNames = Object.keys(flow.flags).sort();
      if (flagNames.length) {
        flagsEl.hidden = false;
        flagsEl.textContent = "Fraud flags recorded: " + flagNames.join(", ") + ".";
      } else {
        flagsEl.hidden = true;
        flagsEl.textContent = "";
      }
      var btn = card.querySelector(".focus-btn");
      var isFocused = state.focusedId === def.id;
      btn.setAttribute("aria-pressed", isFocused ? "true" : "false");
      btn.textContent = isFocused
        ? "In the spotlight now"
        : "Focus this flow (key " + (FLOW_DEFS.indexOf(def) + 1) + ")";

      var seg = document.getElementById("seg-" + def.id);
      seg.style.width = pct + "%";
      seg.textContent = pct >= 8 ? def.name.split(" ")[0] + " " + pct.toFixed(0) + "%" : "";
      seg.title = def.name + ": " + flow.alloc + " units (" + pct.toFixed(1) + "%)";
      summaryParts.push(def.name + " " + flow.alloc);
    });
    var focused = state.flows[state.focusedId];
    var background = FLOW_DEFS
      .filter(function (d) { return !(state.flows[d.id].signal || {}).visible; })
      .map(function (d) { return d.name + " " + state.flows[d.id].alloc; });
    document.getElementById("tick-summary").textContent =
      "Tick " + state.tick + ": " + focused.def.name + " (focused) receives " +
      focused.alloc + " units. " +
      (background.length
        ? "Invisible/background flows still receive " + background.join(", ") +
          " units from the fairness floor — yielding, never zero."
        : "Every flow is currently visible.") +
      " Allocations: " + summaryParts.join(" · ") + ".";
    document.getElementById("stacked-bar").setAttribute("aria-label",
      "Stacked allocation bar, tick " + state.tick + ": " + summaryParts.join(", ") + " units.");
  }

  function announce(message) {
    document.getElementById("announcer").textContent = message;
  }

  function focusFlow(id) {
    if (state.focusedId === id) {
      announce(state.flows[id].def.name + " is already in the spotlight.");
      return;
    }
    state.focusedId = id;
    state.flows[id].visible = true;
    announce("Spotlight moved to " + state.flows[id].def.name +
      ". Allocation will follow over the next few ticks (EMA lag).");
    if (!state.playing) tick(); else render();
  }

  function setPlaying(playing) {
    state.playing = playing;
    var btn = document.getElementById("play-pause");
    btn.textContent = playing ? "Pause" : "Play";
    btn.setAttribute("aria-pressed", playing ? "true" : "false");
    if (timer) { clearInterval(timer); timer = null; }
    if (playing) timer = setInterval(tick, TICK_MS);
  }

  function reset() {
    var ghost = state ? state.ghost : true;
    state = freshState();
    state.ghost = ghost;
    document.getElementById("fraud-toggle").setAttribute("aria-pressed", "false");
    document.getElementById("fraud-toggle").textContent =
      "Make the coupon tab fake its signals";
    buildCards();
    tick();
    setPlaying(true);
    announce("Simulation reset. Focused video is in the spotlight; background flows are on the fairness floor.");
  }

  function init() {
    state = freshState();
    buildCards();
    document.getElementById("play-pause").addEventListener("click", function () {
      setPlaying(!state.playing);
      announce(state.playing ? "Simulation playing." : "Simulation paused at tick " + state.tick + ".");
    });
    document.getElementById("step").addEventListener("click", function () {
      setPlaying(false);
      tick();
      announce("Stepped to tick " + state.tick + ".");
    });
    document.getElementById("reset").addEventListener("click", reset);
    document.getElementById("fraud-toggle").addEventListener("click", function () {
      state.fraudOn = !state.fraudOn;
      this.setAttribute("aria-pressed", state.fraudOn ? "true" : "false");
      this.textContent = state.fraudOn
        ? "Stop the coupon tab faking signals"
        : "Make the coupon tab fake its signals";
      announce(state.fraudOn
        ? "Coupon pop-up tab is now faking signals: focused with 50 interactions while invisible. Watch it get flagged, its trust collapse, and its share shrink to the floor."
        : "Coupon pop-up tab stopped faking. Trust now recovers by +0.02 per clean tick.");
      if (!state.playing) tick();
    });
    document.getElementById("ghost-toggle").addEventListener("change", function () {
      state.ghost = this.checked;
      render();
    });
    document.addEventListener("keydown", function (event) {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      var tag = (event.target && event.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      var n = parseInt(event.key, 10);
      if (n >= 1 && n <= FLOW_DEFS.length) focusFlow(FLOW_DEFS[n - 1].id);
    });

    var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    setTimeout(function () {
      document.getElementById("loading").hidden = true;
      document.getElementById("app").hidden = false;
      tick();
      setPlaying(true);
      announce("Simulation running. Focused video is in the spotlight; photo backup and software update yield in the background on the fairness floor.");
    }, reduced ? 60 : 400);

    /* Small read-only handle for automated verification. */
    window.__attentionDemo = {
      getState: function () {
        var out = { tick: state.tick, focusedId: state.focusedId,
                    fraudOn: state.fraudOn, playing: state.playing, flows: {} };
        FLOW_DEFS.forEach(function (def) {
          var f = state.flows[def.id];
          out.flows[def.id] = { alloc: f.alloc, trust: f.trust, score: f.score,
            flagged: f.flaggedThisTick,
            flags: Object.keys(f.flags).sort() };
        });
        return out;
      }
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
