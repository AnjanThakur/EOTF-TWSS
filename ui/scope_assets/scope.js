const colours = ["#6fe1cb", "#82caff", "#ffc46e", "#c8a8fa", "#f39eb6", "#b2df85"];
const viewers = new WeakMap();

function decode(values) {
  if (!values) return new Float32Array();
  const bytes = Uint8Array.from(atob(values), byte => byte.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}

function frame(data) {
  return {
    ...data,
    times: decode(data.times),
    freq: decode(data.freq),
    channels: data.channels.map(channel => ({
      ...channel,
      raw: decode(channel.raw), filtered: decode(channel.filtered),
      rawMax: decode(channel.rawMax), filteredMax: decode(channel.filteredMax),
      psd: decode(channel.psd),
    })),
  };
}

function lowerBound(values, target) {
  let first = 0;
  let end = values.length;
  while (first < end) {
    const mid = (first + end) >>> 1;
    if (values[mid] < target) first = mid + 1;
    else end = mid;
  }
  return first;
}

function number(value) {
  if (value === 0) return "0";
  return Math.abs(value) >= 10000 || Math.abs(value) < .01
    ? value.toExponential(1) : Number(value.toPrecision(4)).toString();
}

function canvasContext(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(width * dpr);
  const h = Math.round(height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return {ctx, width, height};
}

function line(ctx, x, y, endX, endY, colour) {
  ctx.strokeStyle = colour;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(endX, endY);
  ctx.stroke();
}

function label(ctx, text, x, y, colour = "#a2b7c7", align = "left") {
  ctx.fillStyle = colour;
  ctx.font = "11px ui-monospace, Consolas, monospace";
  ctx.textAlign = align;
  ctx.fillText(text, x, y);
}

function tickLabels(container, ticks, unit) {
  const children = ticks.map(value => {
    const span = document.createElement("span");
    span.textContent = `${Number(value.toFixed(2))} ${unit}`;
    return span;
  });
  container.replaceChildren(...children);
}

function visibleRanges(channels, mode, from, to) {
  const ranges = channels.map(channel => {
    const values = channel[mode];
    const high = channel[mode + "Max"];
    const lows = [];
    const highs = [];
    const step = Math.max(1, Math.floor((to - from) / 500));
    for (let i = from; i < to; i += step) {
      if (Number.isFinite(values[i])) lows.push(values[i]);
      const upper = high.length ? high[i] : values[i];
      if (Number.isFinite(upper)) highs.push(upper);
    }
    lows.sort((a, b) => a - b);
    highs.sort((a, b) => a - b);
    const low = lows[Math.floor((lows.length - 1) * .02)] ?? 0;
    const upper = highs[Math.floor((highs.length - 1) * .98)] ?? low;
    return {centre: (low + upper) / 2, span: upper - low};
  });
  const sizes = ranges.map(range => range.span).filter(value => value > 0).sort((a, b) => a - b);
  return {ranges, fullScale: (sizes[Math.floor(sizes.length / 2)] || 1) * 1.4};
}

function mount(root) {
  const el = Object.fromEntries(
    ["source", "metadata", "recording", "window", "scale", "pause", "all", "empty", "lanes",
      "spectrum", "legend", "psd", "axis", "description", "cursor", "history", "scrub"]
      .map(key => [key, root.querySelector(`[data-${key}]`)]),
  );
  const buttons = Array.from(root.querySelectorAll("[data-view]"));
  let latest;
  let paused = null;
  let mode = "raw";
  let focus = null;
  let cursor = null;
  let rows = [];
  let names = [];
  let requested = false;

  function schedule() {
    if (requested) return;
    requested = true;
    requestAnimationFrame(() => {
      requested = false;
      if (root.isConnected && latest) draw();
    });
  }

  function selectChannel(index) {
    focus = focus === index ? null : index;
    cursor = null;
    schedule();
  }

  function moveCursor(event, index) {
    const rect = event.currentTarget.getBoundingClientRect();
    cursor = {index, ratio: (event.clientX - rect.left) / rect.width};
    schedule();
  }

  function clearCursor() {
    cursor = null;
    schedule();
  }

  function buildChannels(channels) {
    names = channels.map(channel => channel.name);
    rows = names.map((name, index) => {
      const lane = document.createElement("div");
      lane.className = "scope-row";
      const colour = colours[index % colours.length];
      const channel = document.createElement("button");
      channel.type = "button";
      channel.className = "channel";
      channel.style.setProperty("--channel", colour);
      channel.setAttribute("aria-label", `Focus ${name}`);
      const title = document.createElement("strong");
      title.textContent = name;
      const status = document.createElement("span");
      channel.append(title, status);
      channel.addEventListener("click", () => selectChannel(index));
      const canvas = document.createElement("canvas");
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `${name} waveform`);
      canvas.addEventListener("pointermove", event => moveCursor(event, index));
      canvas.addEventListener("pointerleave", clearCursor);
      lane.append(channel, canvas);
      const legend = document.createElement("button");
      legend.type = "button";
      legend.textContent = name;
      legend.style.setProperty("--channel", colour);
      legend.setAttribute("aria-label", `Focus ${name} spectrum`);
      legend.addEventListener("click", () => selectChannel(index));
      return {lane, channel, status, canvas, legend, colour};
    });
    el.lanes.replaceChildren(...rows.map(row => row.lane));
    el.legend.replaceChildren(...rows.map(row => row.legend));
    focus = null;
  }

  function drawWaveforms(data, seconds, end) {
    const start = end - seconds;
    const from = lowerBound(data.times, start);
    const to = lowerBound(data.times, end + .00001);
    const ticks = Array.from({length: 6}, (_, i) => start + i * seconds / 5);
    tickLabels(el.axis, ticks, "s");
    const {ranges, fullScale} = visibleRanges(data.channels, mode, from, to);
    const scale = fullScale / Number(el.scale.value);
    const step = data.times.length > 1
      ? (data.start < 0 ? (0 - data.start) / Math.max(1, data.count - 1) : 1 / data.rate)
      : Infinity;
    // Reduced frames include peaks per bucket. The nominal bucket size also
    // accounts for uneven deliveries so the trace can break across dropouts.
    const gap = Math.max(1 / data.rate, Math.min(step, 2 / data.rate))
      * Math.ceil(data.count / Math.max(1, data.times.length)) * 2.5;
    rows.forEach((row, i) => {
      const info = canvasContext(row.canvas);
      if (!info) return;
      const {ctx, width, height} = info;
      const half = height / 2;
      const projectX = time => (time - start) * width / seconds;
      const projectY = value => half - (value - ranges[i].centre) * (height - 9) / scale;
      for (const tick of ticks) line(ctx, projectX(tick), 0, projectX(tick), height, "#253d4e");
      line(ctx, 0, half, width, half, "#294454");
      const trace = data.channels[i][mode];
      const high = data.channels[i][mode + "Max"];
      ctx.strokeStyle = row.colour;
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      for (let j = from; j < to; j++) {
        const x = projectX(data.times[j]);
        const lowY = projectY(trace[j]);
        if (high.length) {
          ctx.moveTo(x, lowY);
          ctx.lineTo(x, projectY(high[j]));
        } else if (j === from || data.times[j] - data.times[j - 1] > gap) {
          ctx.moveTo(x, lowY);
        } else {
          ctx.lineTo(x, lowY);
        }
      }
      ctx.stroke();
      for (const marker of data.markers) {
        if (marker.time < start || marker.time > end) continue;
        const x = projectX(marker.time);
        line(ctx, x, 0, x, height, "#ffc46e");
        if (i === (focus ?? 0)) label(ctx, marker.name, x + 4, 13, "#ffc46e");
      }
      if (cursor) {
        const x = cursor.ratio * width;
        line(ctx, x, 0, x, height, "#acc5d7");
      }
    });
    const labelText = mode === "filtered" ? `Display filter · ${data.preset}` : "Original samples";
    el.description.textContent = data.count
      ? `${labelText} · ${number(scale)} ${data.unit} per lane · ${data.timeBasis}`
      : "Original and filtered waveforms will appear here";
    el.cursor.textContent = "";
    if (cursor && data.count && from < to) {
      const t = start + cursor.ratio * seconds;
      const next = lowerBound(data.times, t);
      const prev = Math.max(0, next - 1);
      const index = next === data.times.length || t - data.times[prev] < data.times[next] - t ? prev : next;
      if (index < from || index >= to || Math.abs(data.times[index] - t) > gap) return;
      const channel = data.channels[cursor.index];
      const v = number(channel[mode][index]);
      const maximum = channel[mode + "Max"];
      const value = maximum.length ? `${v} to ${number(maximum[index])}` : v;
      el.cursor.textContent = `${channel.name} · ${data.times[index].toFixed(2)} s · ${value} ${data.unit}`;
    }
  }

  function drawSpectrum(data) {
    const {ctx, width, height} = canvasContext(el.psd) || {};
    if (!ctx) return;
    const series = data.channels.map((ch, index) => ({ch, index}))
      .filter(({ch, index}) => ch.psd.length && (focus === null || index === focus));
    el.cursor.textContent = "";
    el.description.textContent = `Original samples · PSD in dB relative to 1 ${data.unit}²/Hz`;
    if (!series.length) {
      label(ctx, data.psdSeconds < 2 ? "Capture two seconds to see the spectrum" : "No measurable power in view",
        width / 2, height / 2, "#a2b7c7", "center");
      return;
    }
    const left = 48;
    const plotWidth = Math.max(1, width - left - 20);
    const plotHeight = height - 36;
    const maxHz = data.freq.at(-1);
    const peak = Math.max(...series.map(({ch}) => Math.max(...ch.psd)));
    const top = Math.ceil((peak + 4) / 20) * 20;
    const x = hz => left + hz / maxHz * plotWidth;
    const y = db => 10 + (top - Math.max(top - 100, db)) * plotHeight / 100;
    const freqStep = maxHz >= 100 ? 25 : maxHz >= 50 ? 10 : 5;
    for (let hz = 0; hz <= maxHz; hz += freqStep) {
      line(ctx, x(hz), 10, x(hz), plotHeight + 10, "#253d4e");
      label(ctx, `${hz} Hz`, x(hz), height - 8, "#a2b7c7", "center");
    }
    for (let db = top; db >= top - 100; db -= 20) {
      line(ctx, left, y(db), left + plotWidth, y(db), "#253d4e");
      label(ctx, `${db}`, left - 8, y(db) + 4, "#a2b7c7", "right");
    }
    if (data.lineHz <= maxHz) {
      ctx.setLineDash([3, 4]);
      line(ctx, x(data.lineHz), 10, x(data.lineHz), plotHeight + 10, "#d99456");
      ctx.setLineDash([]);
      label(ctx, `${data.lineHz} Hz mains`, x(data.lineHz) - 6, 24, "#ffc46e", "right");
    }
    for (const {ch, index} of series) {
      ctx.beginPath();
      ctx.strokeStyle = rows[index].colour;
      ctx.lineWidth = 1.4;
      ch.psd.forEach((value, j) => {
        if (j === 0) ctx.moveTo(x(data.freq[j]), y(value));
        else ctx.lineTo(x(data.freq[j]), y(value));
      });
      ctx.stroke();
    }
    if (cursor) {
      const position = cursor.ratio * width;
      if (position < left || position > left + plotWidth) return;
      const hz = (position - left) / plotWidth * maxHz;
      line(ctx, position, 10, position, plotHeight + 10, "#acc5d7");
      const index = Math.min(data.freq.length - 1, lowerBound(data.freq, hz));
      const power = series.length === 1 ? ` · ${number(series[0].ch.psd[index])} dB` : "";
      el.cursor.textContent = `${data.freq[index].toFixed(1)} Hz${power}`;
    }
  }

  function draw() {
    const data = paused || latest;
    if (data.channels.length !== names.length || data.channels.some((ch, i) => ch.name !== names[i])) {
      buildChannels(data.channels);
    }
    const available = Math.max(0, -data.start);
    const spectrum = mode === "spectrum";
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.view === mode));
      button.disabled = !data.count;
    }
    for (const option of el.window.options) option.disabled = Number(option.value) > data.historySeconds;
    if (el.window.selectedOptions[0].disabled) {
      el.window.value = Array.from(el.window.options).filter(option => !option.disabled).at(-1).value;
    }
    const seconds = Number(el.window.value);
    const history = Math.max(0, available - seconds);
    el.scrub.max = history;
    const offset = Number(el.scrub.value);
    const end = paused && !spectrum ? -offset : 0;
    const status = latest.status === "Demo" ? "Demo · simulated" : latest.status;
    el.source.dataset.kind = latest.status;
    if (el.source.textContent !== status) el.source.textContent = status;
    el.metadata.textContent = [
      data.rate ? `${number(data.rate)} Hz source` : "",
      `${data.channels.length} channels`,
      data.count ? `${available.toFixed(1)} s buffered` : "",
      data.channels.some(channel => channel.status === "REJECT") ? "Channel check required" : "",
    ].filter(Boolean).join("  ·  ");
    el.recording.hidden = latest.recordingSeconds === null;
    if (!el.recording.hidden) el.recording.textContent = `● Recording ${latest.recordingSeconds.toFixed(1)} s`;
    el.pause.disabled = !data.count;
    el.pause.textContent = paused ? "Resume view" : "Pause view";
    el.pause.setAttribute("aria-pressed", String(Boolean(paused)));
    el.window.disabled = !data.count || spectrum;
    el.scale.disabled = el.window.disabled;
    el.all.hidden = focus === null;
    el.history.hidden = !paused || spectrum || history < .05;
    el.empty.hidden = Boolean(data.count);
    el.axis.hidden = spectrum;
    el.lanes.hidden = spectrum;
    el.spectrum.hidden = !spectrum;
    rows.forEach((row, i) => {
      const channel = data.channels[i];
      const status = {"NO MAJOR ISSUES DETECTED": "OK", "INSUFFICIENT DATA": "Collecting"}[channel.status] || channel.status;
      row.status.textContent = status === "WAITING" ? "Waiting" : status;
      row.channel.dataset.kind = status;
      row.channel.title = channel.detail || channel.status;
      row.channel.setAttribute("aria-pressed", String(focus === i));
      row.legend.setAttribute("aria-pressed", String(focus === i));
      row.lane.classList.toggle("focus", focus === i);
      row.lane.hidden = focus !== null && focus !== i;
    });
    if (spectrum) drawSpectrum(data);
    else drawWaveforms(data, seconds, end);
  }

  for (const button of buttons) button.addEventListener("click", () => {
    mode = button.dataset.view;
    clearCursor();
  });
  for (const control of [el.window, el.scale, el.scrub]) control.addEventListener("input", clearCursor);
  el.pause.addEventListener("click", () => {
    paused = paused ? null : latest;
    el.scrub.value = 0;
    clearCursor();
  });
  el.all.addEventListener("click", () => selectChannel(focus));
  el.psd.addEventListener("pointermove", event => moveCursor(event, -1));
  el.psd.addEventListener("pointerleave", clearCursor);

  return {
    update(data) {
      if (latest && latest.identity !== data.identity) {
        paused = null;
        cursor = null;
        focus = null;
        mode = "raw";
      }
      // Reuse the decoded frame when an offline view receives the same data.
      const unchanged = latest && latest.identity === data.identity &&
        latest.latest === data.latest && latest.count === data.count;
      latest = unchanged ? {...latest, status: data.status, recordingSeconds: data.recordingSeconds} : frame(data);
      schedule();
    },
    schedule,
  };
}

export default function ({data, parentElement}) {
  const root = parentElement.querySelector(".eeg-scope");
  if (!root || !data) return;
  if (!viewers.has(root)) viewers.set(root, mount(root));
  const viewer = viewers.get(root);
  viewer.update(data);
  const observer = new ResizeObserver(viewer.schedule);
  observer.observe(root);
  return () => observer.disconnect();
}
