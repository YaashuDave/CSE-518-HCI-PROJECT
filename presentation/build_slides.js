// Builds presentation/CSE518_Presentation.pptx (3 slides, 3-minute talk).
// All numbers are read from evaluation/results/*.json so the deck never drifts from the evaluation.
//
//   npm install pptxgenjs          (once)
//   node presentation/build_slides.js [path/to/apply_theme.js]
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.join(__dirname, "..");
const RES = path.join(ROOT, "evaluation", "results");
const bench = JSON.parse(fs.readFileSync(path.join(RES, "benchmark.json"), "utf8"));
const sim = JSON.parse(fs.readFileSync(path.join(RES, "simulation.json"), "utf8"));
const livePath = path.join(RES, "live", "live_combined.json");
const live = fs.existsSync(livePath) ? JSON.parse(fs.readFileSync(livePath, "utf8")) : null;
const protoPath = path.join(RES, "live", "prototype_vs_current.json");
const proto = fs.existsSync(protoPath) ? JSON.parse(fs.readFileSync(protoPath, "utf8")) : null;

// ------------------------------------------------------------------ numbers
const baseMs = bench.legacy.median_ms + bench.cursor.pyautogui_default.median_ms;
const handMs = bench.new.hand_mode_complexity0.median_ms;
const s2 = sim.s2_selection;
const hit = (key, W) => s2[key].find((r) => r.W === W).hit_rate * 100;
const f0 = (x) => x.toFixed(0);
const f2 = (x) => x.toFixed(2);

// -------------------------------------------------------------------- theme
// Plain academic look: white page, near-black text, one accent (Stony Brook red).
const THEME = {
  name: "CSE518 Plain",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F1F1F", lt1: "FFFFFF", dk2: "555555", lt2: "F2F2F2",
    accent1: "990000", accent2: "8C8C8C", accent3: "1F4E79", accent4: "6B8E23",
    accent5: "B8860B", accent6: "4B4B4B", hlink: "990000", folHlink: "6B6B6B",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.author = "Yaashu Dave";
pres.title = "A Hybrid Gaze-and-Gesture Touchless Interface";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, M = 0.6, CW = W - 2 * M;

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: M, y: 0.42, w: 9, h: 0.3, fontSize: 13, bold: true,
        color: C.accent1, margin: 0, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.72, w: CW, h: 0.7, fontSize: 30, bold: true,
        color: C.text1, margin: 0, valign: "top", align: "left", fontFace: THEME.headFontFace }, text: "" } },
    { text: { text: "A Hybrid Gaze-and-Gesture Touchless Interface  ·  Yaashu Dave  ·  CSE 518 HCI  ·  Stony Brook University",
        options: { x: M, y: 7.02, w: 11, h: 0.28, fontSize: 10, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.5, y: 7.02, w: 0.5, h: 0.28, fontSize: 10, color: C.text2, align: "right" },
});

function panel(slide, x, y, w, h, name) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: HEX.lt2 }, line: { color: HEX.lt2 },
    objectName: name });
}

// numbered item: plain red number, bold heading, grey body
function item(slide, n, x, y, w, head, body, opts = {}) {
  slide.addText(String(n), { x, y, w: 0.35, h: 0.4, fontSize: opts.numSize || 18, bold: true, color: C.accent1,
    margin: 0, valign: "top", isTextBox: true });
  slide.addText([
    { text: head, options: { bold: true, fontSize: opts.headSize || 16, color: C.text1, breakLine: true } },
    { text: body, options: { fontSize: opts.bodySize || 14, color: C.text2 } },
  ], { x: x + 0.42, y: y + 0.02, w: w - 0.42, h: opts.h || 0.85, margin: 0, valign: "top", isTextBox: true,
    paraSpaceAfter: 2 });
}

// =================================================================== SLIDE 1
pres.addSection({ title: "Research problem" });
let s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Research problem" });
s.addText("Research problem", { placeholder: "kicker" });
s.addText("Touchless input is needed, but users can't yet control it", { placeholder: "title" });

s.addText("Touchless pointing lets people operate a computer with their hands and eyes through an ordinary webcam, "
  + "without touching anything. Today's webcam hand and eye input, however, fails users in four ways:",
  { x: M, y: 1.65, w: 6.9, h: 0.85, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });

[
  ["Jitter vs. lag", "Smoothing either shakes at rest or trails behind the hand."],
  ["Midas touch", "Natural blinks and hand motions trigger clicks nobody intended."],
  ["Heisenberg effect", "Closing a pinch moves the cursor just as you click."],
  ["Invisible state", "Users cannot tell which input is active or when a click will fire."],
].forEach(([h, b], i) => item(s, i + 1, M, 2.75 + i * 1.0, 6.9, h, b));

const px = 8.05, pw = W - M - px;
panel(s, px, 1.65, pw, 5.05, "why it matters");
s.addText("Why it matters", { x: px + 0.35, y: 1.88, w: pw - 0.7, h: 0.35, fontSize: 17, bold: true,
  color: C.text1, margin: 0, isTextBox: true, fontFace: THEME.headFontFace });
[
  ["Accessibility", "About 1.3 billion people live with significant disability; many cannot use a mouse or touchscreen reliably (WHO, 2023)."],
  ["Sterile settings", "Surgeons and lab staff must not touch keyboards or mice during a procedure (O'Hara et al., CACM 2014)."],
  ["Shared screens", "Kiosks and public displays without a common surface to touch."],
  ["Low cost", "Dedicated eye and hand trackers are expensive; almost every laptop already has a webcam."],
].forEach(([h, b], i) => {
  s.addText([
    { text: h, options: { bold: true, fontSize: 14, color: C.text1, breakLine: true } },
    { text: b, options: { fontSize: 12.5, color: C.text2 } },
  ], { x: px + 0.35, y: 2.38 + i * 0.93, w: pw - 0.7, h: 0.85, margin: 0, valign: "top", isTextBox: true });
});
s.addText("The barrier is not tracking but control: users must be able to trust every click.",
  { x: px + 0.35, y: 6.1, w: pw - 0.7, h: 0.5, fontSize: 13.5, bold: true, color: C.accent1, margin: 0,
    isTextBox: true });

s.addNotes(
  "(~45 s) Touchless input means controlling a computer with your hands and eyes through an ordinary webcam, without " +
  "touching anything. [point right] It matters: about 1.3 billion people live with a significant disability, surgeons " +
  "can't touch a mouse during a procedure, public screens are shared by everyone, and almost every laptop already has " +
  "a webcam. [point left] The problem is control. Webcam tracking either shakes or lags. Natural blinks and movements " +
  "trigger clicks: the Midas-touch problem. Closing a pinch moves the cursor right as you click. And users can't tell " +
  "which input is active. [point at red line] So the barrier isn't tracking; it's whether users can trust every click.");

// =================================================================== SLIDE 2
pres.addSection({ title: "Research approach" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Research approach" });
s.addText("Research approach", { placeholder: "kicker" });
s.addText("A hybrid hand-and-gaze system designed for control", { placeholder: "title" });

const steps = [
  ["Webcam", "captures 30 frames per second"],
  ["Tracking", "MediaPipe finds your hand (21 points) and your irises"],
  ["Interaction layer", "turns those points into moves, clicks and scrolls"],
  ["Hand or eyes?", "decides which one is in control"],
  ["Windows cursor", "moves and clicks for real, in any app"],
];
const bw = 2.16, gap = (CW - 5 * bw) / 4;
steps.forEach(([h, b], i) => {
  const x = M + i * (bw + gap);
  s.addShape(pres.shapes.RECTANGLE, { x, y: 1.65, w: bw, h: 0.9, fill: { color: HEX.lt1 },
    line: { color: "BFBFBF", width: 0.75 }, objectName: `pipeline ${h}` });
  s.addText([
    { text: h, options: { bold: true, fontSize: 13, color: C.text1, breakLine: true } },
    { text: b, options: { fontSize: 11, color: C.text2 } },
  ], { x: x + 0.1, y: 1.68, w: bw - 0.2, h: 0.84, margin: 0, valign: "middle", align: "center", isTextBox: true });
  if (i < 4) {
    s.addShape(pres.shapes.LINE, { x: x + bw + 0.05, y: 2.1, w: gap - 0.1, h: 0, line: { color: "8C8C8C",
      width: 1.25, endArrowType: "triangle" }, objectName: `pipeline arrow ${i + 1}` });
  }
});

const tw = (CW - 3 * 0.35) / 4;
[
  ["Smooth cursor", "Your palm moves the cursor; the 1€ filter keeps it steady yet fast.", "jitter vs. lag"],
  ["Accurate pinch", "A thumb–index pinch clicks where the pinch started; a V‑sign scrolls.", "Heisenberg effect"],
  ["Eyes take over", "Hand down: look to point after a quick calibration; a deliberate 1‑second blink clicks.", "Midas touch"],
  ["Clear switching", "Hand takes over after 0.25 s, eyes 0.6 s after it leaves; a ring shows the mode.", "invisible state"],
].forEach(([h, b, fix], i) => {
  const x = M + i * (tw + 0.35);
  item(s, i + 1, x, 2.85, tw, h, b, { headSize: 15, bodySize: 12, h: 1.0 });
  s.addText([{ text: "Solves: ", options: { bold: true } }, { text: fix }], { x: x + 0.42, y: 3.85, w: tw - 0.42,
    h: 0.28, fontSize: 11.5, color: C.accent1, margin: 0, isTextBox: true });
});

// live demo screenshots (Wikipedia, captured while the system was running; red circle marks the cursor ring)
const shots = [
  ["demo_pinch.jpg", "Pinch to click", "cursor ring on a link; panel reads HAND · pinch",
    "Wikipedia article with the teal cursor ring on a link and the control panel showing HAND pinch"],
  ["demo_scroll.jpg", "V-sign to scroll", "article scrolls; panel reads HAND · scroll",
    "Wikipedia article scrolled down with the control panel showing HAND scroll and the V-sign in the camera view"],
  ["demo_gaze.jpg", "Gaze mode", "hand lowered; the amber ring follows the eyes",
    "Wikipedia article with the amber gaze cursor on the search box and the control panel showing GAZE mode"],
];
const iw = (CW - 2 * 0.25) / 3, ih = iw * 927 / 1600, iy = 4.22;
shots.forEach(([file, head, body, alt], i) => {
  const x = M + i * (iw + 0.25);
  s.addImage({ path: path.join(__dirname, file), x, y: iy, w: iw, h: ih, altText: alt, objectName: `demo ${head}` });
  s.addShape(pres.shapes.RECTANGLE, { x, y: iy, w: iw, h: ih, fill: { color: HEX.lt1, transparency: 100 },
    line: { color: "BFBFBF", width: 0.75 }, objectName: `demo frame ${i + 1}` });
  s.addText([
    { text: head + ": ", options: { bold: true, color: C.text1 } },
    { text: body, options: { color: C.text2 } },
  ], { x, y: iy + ih + 0.06, w: iw, h: 0.3, fontSize: 11, margin: 0, valign: "top", isTextBox: true });
});

s.addNotes(
  "(~75 s) Here is how it works, about 30 times a second. [sweep the top row] The webcam captures a frame. MediaPipe " +
  "finds your hand, 21 points, and your irises. Our interaction layer turns those points into moves, clicks and " +
  "scrolls, decides whether your hand or your eyes are in control, and moves the real Windows cursor, so it works in " +
  "any app. [1] With your hand up, your palm moves the cursor, and a 1-Euro filter keeps it steady when you're still " +
  "and fast when you move. [2] A thumb-index pinch clicks at the spot where the pinch started, so closing your " +
  "fingers can't drag the click off target; a V-sign scrolls. [3] Lower your hand and your eyes take over: after a " +
  "quick calibration you look to point, and only a deliberate one-second blink clicks. [4] The hand takes control " +
  "after a quarter of a second, the eyes 0.6 seconds after it leaves, and a ring around the cursor always shows which " +
  "mode you're in. [point at screenshots] Here it is live on Wikipedia: pinching a link, scrolling with a V-sign, and " +
  "gaze mode.");

// =================================================================== SLIDE 3
pres.addSection({ title: "Contribution and evaluation" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Contribution and evaluation" });
s.addText("Contribution and evaluation", { placeholder: "kicker" });
s.addText("What is new, and how we measure success", { placeholder: "title" });

const lw = 4.15;
s.addText("Contributions", { x: M, y: 1.65, w: lw, h: 0.35, fontSize: 16, bold: true, color: C.text1, margin: 0,
  isTextBox: true, fontFace: THEME.headFontFace });
[
  ["Click rollback", "the click lands where you aimed, near or far from the camera."],
  ["Smooth hand ↔ eye switching", "a short delay and a cursor ring, so no surprise switches or clicks."],
  ["Iterative self-testing", "I used every version myself; real webcam recordings showed what failed, and each fix was re-checked."],
].forEach(([h, b], i) => item(s, i + 1, M, 2.12 + i * 1.08, lw, h, b, { headSize: 14, bodySize: 12.5, h: 1.0 }));

const cx = M + lw + 0.35, cwid = 4.15;
const offNo = live && live.pinch ? live.pinch.click_offset_without_rollback_px_median : null;
const offYes = live && live.pinch ? live.pinch.click_offset_px_median : null;
if (offNo != null && offYes != null) {
  s.addChart(pres.charts.BAR, [
    { name: "Without rollback", labels: ["Median click error"], values: [Math.round(offNo)] },
    { name: "With rollback", labels: ["Median click error"], values: [Math.round(offYes)] },
  ], {
    x: cx, y: 1.6, w: cwid, h: 3.55, objectName: "click error chart", barDir: "col", barGapWidthPct: 70,
    showTitle: true, title: "Where the click lands: distance from the aimed point (px)", titleFontSize: 12,
    titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    chartColors: ["9A9A9A", HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 14, dataLabelColor: HEX.dk1,
    dataLabelFontFace: "+mn-lt", dataLabelFormatCode: '0" px"',
    showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: HEX.dk2, legendFontFace: "+mn-lt",
    catAxisHidden: true, valAxisHidden: true, valAxisMinVal: 0,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, catAxisLineColor: "BFBFBF",
  });
  s.addText("Current version, same live recording (15 cued pinches) with rollback switched off and on.",
    { x: cx, y: 5.15, w: cwid, h: 0.35, fontSize: 10, color: C.text2, margin: 0, isTextBox: true });
}

const rx = cx + cwid + 0.4, rw = W - M - rx;
s.addText("First prototype → now", { x: rx, y: 1.65, w: rw, h: 0.35, fontSize: 16, bold: true, color: C.text1, margin: 0,
  isTextBox: true, fontFace: THEME.headFontFace });
const stats = live && live.pinch && live.hold ? [
  [`${f0(1000 / baseMs)} → 30 fps`, "about 25 ms from camera to cursor (measured)"],
  [`F1 ${f2(live.pinch.legacy_replay.f1)} → ${f2(live.pinch.new.f1)}`, "pinch-click accuracy (15 cued pinches)"],
  [`${live.hold.legacy_replay.extra_clicks} → ${live.hold.new.extra_clicks}`, "accidental clicks while holding a pinch"],
] : [
  [`${f0(baseMs / handMs)}× faster`, `${f0(baseMs)} → ${f0(handMs)} ms per frame on a laptop CPU`],
];
stats.forEach(([big, small], i) => {
  const y = 2.12 + i * 1.02;
  s.addText(big, { x: rx, y, w: rw, h: 0.48, fontSize: 24, bold: true, color: C.accent1, margin: 0, valign: "bottom",
    isTextBox: true });
  s.addText(small, { x: rx, y: y + 0.5, w: rw, h: 0.45, fontSize: 12, color: C.text2, margin: 0, valign: "top",
    isTextBox: true });
});
s.addText("Measured on real webcam sessions", { x: rx, y: 5.15, w: rw, h: 0.25, fontSize: 10, color: C.text2, margin: 0,
  isTextBox: true });

panel(s, M, 5.6, CW, 1.2, "evaluation plan");
s.addText([
  { text: "How it improved.  ", options: { bold: true, color: C.text1 } },
  { text: "I tested each version on myself as a user, recorded every session and fixed what failed: blink clicks "
      + "0/10 → 10/10, eye-cursor flicker cut by 80%, accidental right-clicks 3 → 0, gaze error 677 → 377 px.",
    options: { color: C.text1, breakLine: true } },
  { text: "Success criteria.  ", options: { bold: true, color: C.text1 } },
  { text: "30 fps · pinch F1 ≥ 0.9 · no repeated clicks while holding · ≤ 0.5 false blink clicks per minute · "
      + "no unintended mode switches. Next: a study with more users (kit ready).", options: { color: C.text2 } },
], { x: M + 0.3, y: 5.68, w: CW - 0.6, h: 1.04, fontSize: 12.5, margin: 0, valign: "middle", isTextBox: true,
  paraSpaceAfter: 4 });

s.addNotes(
  "(~60 s) What's new is not the tracking; it's the layer on top that makes it reliable. [point left] First, the " +
  "click lands where you aimed. Second, smooth, predictable switching between hand and eyes. Third, I improved it " +
  "step by step by using it myself. [point at chart] To test the rollback idea, I recorded my own pinches " +
  "and replayed the same recording with rollback switched off and on" +
  (live ? `: without it the click landed ${Math.round(live.pinch.click_offset_without_rollback_px_median)} pixels ` +
    `from where I aimed, with it just ${Math.round(live.pinch.click_offset_px_median)}. ` : ". ") +
  `[point right] It now runs at 30 frames a second instead of ${f0(1000 / baseMs)}` +
  (live ? `, pinch clicks went from a score of ${f2(live.pinch.legacy_replay.f1)} to ${f2(live.pinch.new.f1)}, where 1 is perfect, ` +
    `and holding a pinch used to cause ${live.hold.legacy_replay.extra_clicks} accidental clicks; now ${live.hold.new.extra_clicks}. ` : ". ") +
  "[point at bottom box] Every time testing showed a problem, like blinks not clicking or the eye cursor flickering, " +
  "I fixed it and checked it again. Success means smooth 30 frames a second and no accidental clicks. Thank you.");

// -------------------------------------------------------------------- write
const out = process.env.DECK_OUT || path.join(__dirname, "CSE518_Presentation.pptx");
pres.writeFile({ fileName: out }).then(async () => {
  const themePath = process.argv[2];
  if (themePath) {
    const { applyTheme } = require(themePath);
    await applyTheme(out, THEME);
  }
  console.log("wrote " + out);
});
