// PowerPoint version of ../main.tex, on the VinUni template's layouts and style guide
// (github.com/khanhthanhdev/vinuni-template, powerpoint/build/build.js and STYLE_GUIDE.md).
//   npm install pptxgenjs
//   APPLY_THEME=<pptx skill>/scripts/apply_theme.js node pptx/build.js   -> ../SECD-Clock-DEM.pptx
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");

const DIR = path.join(__dirname, "..");
const LOGO = path.join(DIR, "VinUniLogo.png"); // 287x175
const LOGO_W = path.join(DIR, "VinUniLogo-white.png");
const ICON = path.join(DIR, "VinUniIcon.png");
const OUT = path.join(DIR, "Monotone-Clock.pptx");
const LR = 287 / 175;

// ---------------------------------------------------------------- brand (template)
const HEX = {
	blue: "314B7C", navy: "1D2C4F", red: "C83538", sky: "3B82C4", green: "2E8B57",
	amber: "D48A1E", slate: "5B6475", ink: "1E2433", mist: "EEF1F6", white: "FFFFFF",
	paleBlue: "D5DEEE", softBlue: "AFC3E3", line: "D9DEE7",
};
const THEME = {
	name: "VinUniversity",
	headFontFace: "Arial",
	bodyFontFace: "Arial",
	colors: {
		dk1: HEX.ink, lt1: HEX.white, dk2: HEX.navy, lt2: HEX.mist,
		accent1: HEX.blue, accent2: HEX.red, accent3: HEX.sky, accent4: HEX.green,
		accent5: HEX.amber, accent6: HEX.slate, hlink: HEX.sky, folHlink: HEX.blue,
	},
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Monotone Clock cho Action Chunk";
pres.author = "khanhthanhdev";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const SIZE = { cover: 30, coverSub: 16, section: 34, title: 24, body: 16, sub: 14, caption: 11, footer: 9 };
const M = 0.45;
const EQ = "Cambria Math";

// ---------------------------------------------------------------- layouts (template)
function titleBar() {
	return [
		{ rect: { x: 0, y: 0, w: 10, h: 0.78, fill: { color: C.accent1 } } },
		{ rect: { x: 0, y: 0.75, w: 10, h: 0.03, fill: { color: C.accent2 } } },
		{ image: { path: LOGO_W, x: 10 - M - 0.46 * LR, y: 0.145, h: 0.46, w: 0.46 * LR } },
	];
}
function footer() {
	const y = 5.375, h = 0.25;
	const t = (text, x, w, color, align) => ({
		text: { text, options: { x, y, w, h, fontSize: SIZE.footer, color, align, valign: "middle", margin: [0, 6, 0, 6], isTextBox: true } },
	});
	return [
		{ rect: { x: 0, y, w: 10, h, fill: { color: C.accent1 } } },
		{ rect: { x: 0, y, w: 2.81, h, fill: { color: C.text2 } } },
		{ rect: { x: 7.49, y, w: 2.51, h, fill: { color: C.background2 } } },
		t("khanhthanhdev", M - 0.08, 2.4, C.background1, "left"),
		t("Monotone Clock cho Action Chunk", 2.8, 4.7, C.background1, "center"),
		t("01/12/2026", 7.5, 1.6, C.text2, "right"),
	];
}
const slideNum = { x: 9.1, y: 5.375, w: 0.55, h: 0.25, fontSize: SIZE.footer, color: C.text2, bold: true, align: "right", valign: "middle" };
const titlePh = {
	placeholder: {
		options: { name: "title", type: "title", x: M, y: 0.08, w: 7.7, h: 0.6, fontSize: SIZE.title, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 },
		text: "Tiêu đề slide",
	},
};

pres.defineSlideMaster({
	title: "VIN_COVER",
	background: { color: HEX.white },
	objects: [
		{ image: { path: LOGO, x: (10 - 4.4 * LR) / 2, y: 0.25, h: 4.4, w: 4.4 * LR, transparency: 94 } },
		{ rect: { x: M, y: 0.3, w: 10 - 2 * M, h: 1.3, fill: { color: C.accent1 }, rectRadius: 0.08 } },
		{ placeholder: { options: { name: "title", type: "title", x: M + 0.2, y: 0.36, w: 10 - 2 * M - 0.4, h: 0.72, fontSize: SIZE.cover, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 }, text: "Tiêu đề" } },
		{ placeholder: { options: { name: "subtitle", type: "body", x: M + 0.2, y: 1.08, w: 10 - 2 * M - 0.4, h: 0.42, fontSize: SIZE.coverSub, color: HEX.paleBlue, align: "center", valign: "middle", margin: 0 }, text: "Phụ đề" } },
		{ placeholder: { options: { name: "authors", type: "body", x: M, y: 1.82, w: 10 - 2 * M, h: 0.42, fontSize: 18, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0 }, text: "Tác giả" } },
		{ placeholder: { options: { name: "affiliations", type: "body", x: 2.15, y: 2.3, w: 6.6, h: 0.8, fontSize: 13, color: C.accent6, align: "left", valign: "middle", margin: 0, paraSpaceAfter: 4 }, text: "Đơn vị" } },
		{ placeholder: { options: { name: "date", type: "body", x: M, y: 3.18, w: 10 - 2 * M, h: 0.36, fontSize: 13, color: C.accent6, align: "center", valign: "middle", margin: 0 }, text: "Ngày" } },
		{ image: { path: LOGO, x: (10 - 0.85 * LR) / 2, y: 4.45, h: 0.85, w: 0.85 * LR } },
	],
});
pres.defineSlideMaster({
	title: "VIN_SECTION",
	background: { color: HEX.blue },
	objects: [
		{ image: { path: LOGO_W, x: 5.6, y: 0.6, h: 4.4, w: 4.4 * LR, transparency: 92 } },
		{ placeholder: { options: { name: "number", type: "body", x: 0.8, y: 1.35, w: 3, h: 0.9, fontSize: 54, bold: true, color: HEX.softBlue, valign: "bottom", margin: 0 }, text: "01" } },
		{ placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 8.4, h: 0.8, fontSize: SIZE.section, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "Tên phần" } },
		{ placeholder: { options: { name: "subtitle", type: "body", x: 0.8, y: 3.1, w: 7.5, h: 0.5, fontSize: SIZE.coverSub, color: HEX.paleBlue, valign: "top", margin: 0 }, text: "Mô tả ngắn" } },
		{ image: { path: LOGO_W, x: 10 - M - 0.55 * LR, y: 4.75, h: 0.55, w: 0.55 * LR } },
	],
});
pres.defineSlideMaster({
	title: "VIN_TITLE_ONLY",
	background: { color: HEX.white },
	objects: [...titleBar(), ...footer(), titlePh],
	slideNumber: slideNum,
});
pres.defineSlideMaster({
	title: "VIN_CLOSING",
	background: { color: HEX.white },
	objects: [
		{ image: { path: LOGO, x: (10 - 1.3 * LR) / 2, y: 0.9, h: 1.3, w: 1.3 * LR } },
		{ placeholder: { options: { name: "title", type: "title", x: M, y: 2.5, w: 10 - 2 * M, h: 0.8, fontSize: SIZE.cover, bold: true, color: C.accent1, align: "center", valign: "middle", margin: 0 }, text: "Xin cảm ơn!" } },
		{ placeholder: { options: { name: "subtitle", type: "body", x: M, y: 3.3, w: 10 - 2 * M, h: 0.5, fontSize: SIZE.coverSub, color: C.accent6, align: "center", valign: "top", margin: 0 }, text: "Câu hỏi và thảo luận" } },
	],
});

// ---------------------------------------------------------------- text helpers
// Inline markup: **bold**, !!red bold!!, `code`, x_h or x_{ab} subscript, x^2 or x^{ab} superscript.
function runs(str, base = {}) {
	const out = [];
	let buf = "", bold = false, red = false, i = 0;
	const push = (t, extra = {}) => {
		if (!t) return;
		const o = { ...base };
		if (bold) o.bold = true;
		if (red) { o.bold = true; o.color = C.accent2; }
		out.push({ text: t, options: { ...o, ...extra } });
	};
	while (i < str.length) {
		if (str.startsWith("**", i)) { push(buf); buf = ""; bold = !bold; i += 2; continue; }
		if (str.startsWith("!!", i)) { push(buf); buf = ""; red = !red; i += 2; continue; }
		const c = str[i];
		if (c === "`") {
			push(buf); buf = "";
			const j = str.indexOf("`", i + 1);
			push(str.slice(i + 1, j), { fontFace: "Courier New" });
			i = j + 1;
			continue;
		}
		if ((c === "_" || c === "^") && i + 1 < str.length && str[i + 1] !== " ") {
			push(buf); buf = "";
			let t;
			if (str[i + 1] === "{") { const j = str.indexOf("}", i); t = str.slice(i + 2, j); i = j + 1; }
			else { t = str[i + 1]; i += 2; }
			push(t, c === "_" ? { subscript: true } : { superscript: true });
			continue;
		}
		buf += c;
		i++;
	}
	push(buf);
	if (!out.length) out.push({ text: "", options: { ...base } });
	return out;
}
// Paragraphs: items are strings or { t, sub, plain, num }.
function paras(items, { fs = 14, bullet = true, gap = 6, color } = {}) {
	const out = [];
	let n = 0;
	items.forEach((it, i) => {
		const o = typeof it === "string" ? { t: it } : it;
		const sub = !!o.sub;
		const b = o.plain || !bullet ? false : o.num ? { type: "number", numberStartAt: ++n } : { indent: 15 };
		// Paragraph options go on the first run only: pptxgenjs starts a new paragraph at every run that has them.
		const rs = runs(o.t, { fontSize: sub ? fs - 1 : fs, color: color || (sub ? C.accent6 : C.text1) });
		Object.assign(rs[0].options, { bullet: b, indentLevel: sub ? 1 : 0, paraSpaceAfter: gap });
		rs[rs.length - 1].options.breakLine = i < items.length - 1;
		out.push(...rs);
	});
	return out;
}
const tb = (slide, text, o) => slide.addText(typeof text === "string" ? runs(text, { fontSize: o.fontSize || 14, color: o.color || C.text1 }) : text,
	{ isTextBox: true, margin: 0, color: C.text1, fontSize: 14, valign: "top", ...o });
const note = (slide, text, x, y, w, h = 0.4) => tb(slide, text, { x, y, w, h, fontSize: SIZE.caption, color: C.accent6 });

// ---------------------------------------------------------------- components (template look)
const card = (slide, x, y, w, h, color = C.background2, line) =>
	slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color }, rectRadius: 0.06, ...(line ? { line } : {}) });
function disc(slide, x, y, d, label, color, fs = 12) {
	slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color } });
	tb(slide, label, { x, y, w: d, h: d, fontSize: fs, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function block(slide, x, y, w, h, title, body, color = C.accent1, fs = 13) {
	card(slide, x, y, w, h);
	slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.38, fill: { color }, rectRadius: 0.06 });
	slide.addShape(pres.shapes.RECTANGLE, { x, y: y + 0.26, w, h: 0.12, fill: { color } });
	tb(slide, title, { x: x + 0.15, y, w: w - 0.3, h: 0.38, fontSize: SIZE.sub, bold: true, color: C.background1, valign: "middle" });
	if (body) tb(slide, typeof body === "string" ? runs(body, { fontSize: fs, color: C.text1 }) : body, { x: x + 0.15, y: y + 0.48, w: w - 0.3, h: h - 0.55, fontSize: fs });
}
function keyEq(slide, x, y, w, h, eq, caption) {
	card(slide, x, y, w, h, C.background2, { color: HEX.blue, width: 1.5 });
	tb(slide, runs(eq, { fontSize: 17, italic: true, color: C.text1, fontFace: EQ }), { x: x + 0.1, y: y + 0.06, w: w - 0.2, h: caption ? h - 0.38 : h - 0.12, align: "center", valign: "middle" });
	if (caption) tb(slide, runs(caption, { fontSize: SIZE.caption, color: C.accent6 }), { x: x + 0.1, y: y + h - 0.34, w: w - 0.2, h: 0.28, align: "center" });
}
function takeaway(slide, x, y, w, h, msg, fs = 15) {
	card(slide, x, y, w, h, C.text2);
	tb(slide, "KẾT LUẬN CHÍNH", { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.25, fontSize: SIZE.caption, bold: true, color: HEX.softBlue });
	tb(slide, runs(msg, { fontSize: fs, color: C.background1 }), { x: x + 0.25, y: y + 0.45, w: w - 0.5, h: h - 0.55 });
}
function feature(slide, x, y, w, h, num, title, text, color = C.accent1) {
	card(slide, x, y, w, h);
	disc(slide, x + 0.15, y + 0.15, 0.36, num, color);
	tb(slide, title, { x: x + 0.6, y: y + 0.15, w: w - 0.7, h: 0.36, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
	tb(slide, runs(text, { fontSize: 13, color: C.text1 }), { x: x + 0.15, y: y + 0.62, w: w - 0.3, h: h - 0.7 });
}
function labelBox(slide, x, y, w, h, label, text, color = C.accent1) {
	card(slide, x, y, w, h);
	tb(slide, label, { x: x + 0.1, y, w: 0.8, h, fontSize: 22, bold: true, color, align: "center", valign: "middle" });
	tb(slide, runs(text, { fontSize: 14, color: C.text1 }), { x: x + 0.95, y: y + 0.08, w: w - 1.1, h: h - 0.16, valign: "middle" });
}
function table(slide, rows, { x, y, w, colW, fs = 12, rowH = 0.32, align } = {}) {
	const data = rows.map((r, ri) => r.map((cell, ci) => {
		const head = ri === 0;
		const a = align ? align[ci] : ci ? "center" : "left";
		return {
			text: runs(String(cell), { fontSize: fs, color: head ? C.background1 : C.text1, bold: head }),
			options: { fill: { color: head ? C.accent1 : ri % 2 ? C.background1 : C.background2 }, align: a, valign: "middle" },
		};
	}));
	slide.addTable(data, { x, y, w, colW, rowH, fontSize: fs, color: C.text1, border: { type: "solid", pt: 0.75, color: HEX.line }, margin: [2, 5, 2, 5] });
}
function arrow(slide, x1, y1, x2, y2, color = HEX.red) {
	slide.addShape(pres.shapes.LINE, {
		x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
		flipV: y2 < y1, line: { color, width: 1.5, endArrowType: "triangle" },
	});
}
function seg(slide, x1, y1, x2, y2, color, width) {
	slide.addShape(pres.shapes.LINE, { x: x1, y: Math.min(y1, y2), w: x2 - x1, h: Math.abs(y2 - y1), flipV: y2 < y1, line: { color, width } });
}
function lineChart(slide, x, y, w, h, labels, series, colors, o = {}) {
	const opts = {
		x, y, w, h, chartColors: colors, lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 6,
		showLegend: true, legendPos: "t", legendFontSize: SIZE.caption, legendFontFace: "+mn-lt", legendColor: HEX.slate,
		catAxisLabelColor: HEX.slate, valAxisLabelColor: HEX.slate, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
		catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
		valGridLine: { color: HEX.line, size: 0.75 }, catGridLine: { style: "none" },
		showCatAxisTitle: true, catAxisTitle: o.xTitle, catAxisTitleFontSize: SIZE.caption, catAxisTitleColor: HEX.slate, catAxisTitleFontFace: "+mn-lt",
		showValAxisTitle: true, valAxisTitle: o.yTitle, valAxisTitleFontSize: SIZE.caption, valAxisTitleColor: HEX.slate, valAxisTitleFontFace: "+mn-lt",
		valAxisMinVal: o.min, valAxisMaxVal: o.max, valAxisMajorUnit: o.unit,
		objectName: o.name,
	};
	if (o.fmt) opts.valAxisLabelFormatCode = o.fmt;
	slide.addChart(pres.charts.LINE, series.map((s) => ({ name: s.name, labels, values: s.values })), opts);
}

// ---------------------------------------------------------------- slide builders
let sec = "";
function section(num, title, subtitle) {
	sec = title;
	pres.addSection({ title });
	const s = pres.addSlide({ masterName: "VIN_SECTION", sectionTitle: sec });
	s.addText(num, { placeholder: "number" });
	s.addText(title, { placeholder: "title" });
	s.addText(subtitle, { placeholder: "subtitle" });
}
function slide(title, notes) {
	const s = pres.addSlide({ masterName: "VIN_TITLE_ONLY", sectionTitle: sec });
	s.addText(title, { placeholder: "title" });
	if (notes) s.addNotes(notes);
	return s;
}
const cum = (inc) => { let a = 0; const o = [0]; for (const v of inc) { a += v; o.push(a); } return o.map((v) => +(v / a).toFixed(3)); };
const steps16 = Array.from({ length: 16 }, (_, i) => String(i));
const uniform16 = steps16.map((_, i) => +(i / 15).toFixed(3));

// ================================================================ 1. cover and question
sec = "Mở đầu";
pres.addSection({ title: sec });
let s = pres.addSlide({ masterName: "VIN_COVER", sectionTitle: sec });
s.addText("Monotone Clock cho Action Chunk", { placeholder: "title" });
s.addText("Tách “đi đâu” và “khi nào”: từ SECD tới các cải tiến trên DEM", { placeholder: "subtitle" });
s.addText([{ text: "khanhthanhdev" }, { text: "1", options: { superscript: true } }], { placeholder: "authors" });
s.addText([{ text: "1", options: { superscript: true } }, { text: "College of Engineering and Computer Science, VinUniversity" }], { placeholder: "affiliations" });
s.addText("Lerobot-NexArm, nhóm nghiên cứu · 01/12/2026", { placeholder: "date" });
s.addImage({ path: ICON, x: 1.82, y: 2.59, w: 0.22, h: 0.22 });

s = slide("Câu hỏi của bài trình bày");
labelBox(s, M, 1.1, 9.1, 1.1, "?", "Học riêng một !!đồng hồ thực thi!! (execution clock) có giúp một policy nhỏ, một bước (DEM) bắt vật trên băng chuyền tốt hơn không, hay phần lợi đến từ thứ khác?", C.accent2);
[["1", "Bối cảnh: action chunk và các hướng liên quan"], ["2", "Ý tưởng SECD: curve + monotone clock"], ["3", "Đọc kỹ kết quả SECD"],
	["4", "Cải tiến của tôi: Clock-DEM"], ["5", "Thí nghiệm trên SWEEP-Bench"]].forEach(([n, t], i) => {
	const col = i < 3 ? 0 : 1, row = i < 3 ? i : i - 3;
	const x = M + col * 4.7, y = 2.6 + row * 0.62;
	disc(s, x, y, 0.4, n, C.accent1, 14);
	tb(s, t, { x: x + 0.55, y, w: 4.0, h: 0.4, fontSize: 16, valign: "middle" });
});

// ================================================================ 2. background
section("01", "Bối cảnh và các hướng liên quan", "Action chunk, và vì sao thời gian bị ẩn trong nó");

s = slide("Action chunking là gì?", "Policy không xuất từng lệnh mà xuất cả một chuỗi 16 lệnh. Robot chạy 8 lệnh đầu (0,4 giây), rồi nhìn lại và sinh chunk mới.");
tb(s, paras([
	"Policy nhận quan sát o và xuất cả một **chunk** H lệnh: π(o) = [a_0, a_1, …, a_{H−1}]",
	"Lệnh a_h được gửi tại thời điểm t + h·Δt",
	"Robot thực thi k lệnh đầu rồi **replan** với quan sát mới",
	"Ở đây H = 16, k = 8, Δt = 50 ms (20 Hz). Phổ biến từ ACT và Diffusion Policy",
]), { x: M, y: 1.0, w: 5.0, h: 2.95 });
block(s, 5.75, 1.05, 3.8, 2.85, "Vì sao chunk tốt hơn từng lệnh", paras([
	"Ít lần gọi policy ⇒ ít lỗi tích luỹ",
	"Lệnh trong chunk nhất quán ⇒ chuyển động mượt",
	"Mô hình sinh giữ được nhiều cách làm (đa mode)",
], { fs: 13 }));
for (let i = 0; i < 16; i++) {
	const x = M + i * 0.57;
	s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.2, w: 0.52, h: 0.36, fill: { color: i < 8 ? C.accent2 : HEX.softBlue }, rectRadius: 0.04 });
	tb(s, runs(`a_{${i}}`, { fontSize: 11, color: C.background1, bold: true }), { x, y: 4.2, w: 0.52, h: 0.36, align: "center", valign: "middle" });
}
note(s, "!!thực thi k = 8 lệnh (0,4 s)!!", M, 4.65, 4.5, 0.3);
tb(s, "bỏ đi, replan với quan sát mới", { x: M + 4.56, y: 4.65, w: 4.5, h: 0.3, fontSize: SIZE.caption, color: C.accent6, align: "center" });

s = slide("Các họ policy sinh action chunk");
table(s, [
	["Họ", "Cách sinh chunk", "NFE", "Ghi chú"],
	["Diffusion Policy", "khử nhiễu nhiều bước", "16–100", "252 ms trên Thor (SECD)"],
	["Flow matching", "tích phân trường vận tốc", "~9", ""],
	["Consistency Policy, OneDP", "chưng cất về một bước", "1", "26 ms; cần mô hình thầy"],
	["MeanFlow, MP1", "học vận tốc trung bình", "1", "DEM dùng họ này"],
	["Drifting, DBPO", "kéo/đẩy mẫu sinh về demo", "1", "24 ms; SECD dùng họ này"],
], { x: M, y: 1.05, w: 9.1, colW: [2.6, 2.8, 0.9, 2.8], fs: 13, rowH: 0.36, align: ["left", "left", "center", "left"] });
tb(s, paras([
	"Các họ khác nhau ở **cách sinh**, nhưng giống nhau ở **đầu ra**: một ma trận H × A lệnh trên lưới thời gian cố định",
	"Policy một bước đã giải quyết **độ trễ**. Câu hỏi còn lại: đầu ra có nên có cấu trúc thời gian riêng?",
]), { x: M, y: 3.45, w: 9.1, h: 1.6 });

s = slide("Vấn đề: “đi đâu” và “khi nào” dính vào nhau", "Hai hình dùng cùng một đường đi. Chỉ cần đổi nhịp là vị trí của gần như mọi lệnh đều đổi, nên network phải học lại cả ma trận.");
tb(s, paras([
	"Khoảng cách giữa hai lệnh liền nhau **chính là** vận tốc: không có biến nào riêng cho nhịp",
	"Cùng một đường đi, đổi nhịp ⇒ **gần như mọi số** trong chunk đổi",
	"Δt, H, k cố định; nhịp chỉ đổi được khi sang chunk mới (mỗi 0,4 s)",
	"Băng chuyền 16 m/phút: DP đạt !!0%!!, các policy một bước 31–56%",
]), { x: M, y: 1.0, w: 4.6, h: 4.1 });
{
	const Q = (u) => 0.35 * Math.sin(Math.PI * u) + 0.15 * u;
	const panel = (y0, title, phis, color) => {
		const x0 = 5.45, w = 3.9, h = 1.2;
		const P = (u) => [x0 + u * w, y0 + h - ((Q(u) + 0.03) / 0.5) * h];
		tb(s, title, { x: 5.25, y: y0 - 0.35, w: 4.3, h: 0.3, fontSize: SIZE.caption, color: C.accent6, align: "center" });
		for (let i = 0; i < 40; i++) { const [a, b] = P(i / 40), [c, d] = P((i + 1) / 40); seg(s, a, b, c, d, HEX.line, 4); }
		for (const u of phis) { const [px, py] = P(u); s.addShape(pres.shapes.OVAL, { x: px - 0.055, y: py - 0.055, w: 0.11, h: 0.11, fill: { color } }); }
		const [ex, ey] = P(1);
		s.addShape(pres.shapes.RECTANGLE, { x: ex - 0.07, y: ey - 0.07, w: 0.14, h: 0.14, fill: { color: C.accent4 } });
	};
	panel(1.4, "Clock đều: 16 lệnh cách đều", uniform16, C.accent1);
	panel(3.15, "Nhanh rồi chậm: cùng đường, lệnh dồn về cuối", cum([0.7, 0.8, 0.9, 1.1, 1.3, 1.5, 1.6, 1.6, 1.4, 1.0, 0.6, 0.4, 0.3, 0.25, 0.2]), C.accent2);
	note(s, "Hai chunk 16 lệnh trên cùng một đường đi; ô xanh lá là đích.", 5.25, 4.6, 4.3, 0.3);
}

s = slide("Các hướng liên quan: cấu trúc và thời gian");
table(s, [
	["Hướng", "Ý chính", "Khác SECD ở đâu"],
	["Movement primitives (DMP)", "Một biến **pha** giảm đơn điệu điều khiển tiến trình; hằng số τ quyết định tốc độ", "τ cố định cho cả quỹ đạo, không sinh lại mỗi chunk"],
	["Waypoints, Spline Policy", "Biểu diễn chuyển động gọn bằng điểm mốc hoặc spline", "Có “curve”, chưa có clock học được"],
	["TimewarpVAE", "Học **time warp đơn điệu** và hình dạng từ cả quỹ đạo", "Ngoại tuyến, cả quỹ đạo, không phải policy"],
	["PACE, SPECTRA, ISR", "Chọn số lệnh thực thi; điều tốc độ pha; resample demo", "Đổi k hoặc dữ liệu, không đổi bên trong chunk"],
	["**SECD**", "Curve + **clock đơn điệu trong mỗi chunk**, sinh từ quan sát và nhiễu, 1 NFE", "Giữ nguyên Δt, H, k"],
], { x: M, y: 1.0, w: 9.1, colW: [2.2, 4.0, 2.9], fs: 12, rowH: 0.5, align: ["left", "left", "left"] });
note(s, "Ý tưởng “pha đơn điệu” không mới (DMP, time warping). Cái mới của SECD: sinh nó cho từng chunk, cùng lúc với curve, trong policy một bước.", M, 4.65, 9.1, 0.45);

// ================================================================ 3. SECD idea
section("02", "Ý tưởng SECD", "Curve + monotone clock (Shared Execution-Clock Drifting, arXiv 2609.23305)");

s = slide("Từ điển nhanh");
{
	const rows = [
		["Chunk", "16 lệnh policy xuất ra một lần; mỗi lệnh cách nhau 50 ms"],
		["Curve (“đường ray”)", "Con đường tay robot đi qua, đánh dấu từ 0% tới 100%"],
		["Tiến độ s", "Đã đi được bao nhiêu phần con đường (0 = đầu, 1 = cuối)"],
		["Clock φ_h", "Tới lệnh thứ h, tay đang ở tiến độ nào"],
		["Monotone (đơn điệu)", "Chỉ tăng, không bao giờ giảm: tay chỉ tiến, không lùi"],
		["Logits", "Các số tuỳ ý (âm, dương) mà network xuất ra"],
		["Softmax", "Biến logits thành các phần dương, cộng lại bằng 1"],
		["PMF / CDF", "Phân phối xác suất / phân phối cộng dồn (môn xác suất)"],
		["Demo", "Chuyển động mẫu do người điều khiển robot làm"],
	];
	rows.forEach(([t, d], i) => {
		const y = 1.0 + i * 0.45;
		tb(s, runs(t, { fontSize: 14, bold: true, color: C.accent1 }), { x: M, y, w: 2.6, h: 0.42, valign: "middle" });
		tb(s, d, { x: M + 2.7, y, w: 6.4, h: 0.42, fontSize: 14, valign: "middle" });
		if (i < rows.length - 1) s.addShape(pres.shapes.LINE, { x: M, y: y + 0.43, w: 9.1, h: 0, line: { color: HEX.line, width: 0.75 } });
	});
}

s = slide("Ý tưởng: tách chunk làm hai", "Thay vì xuất thẳng 16 lệnh, network xuất hai thứ: con đường và đồng hồ. Lệnh thứ h là điểm trên đường tại vị trí đồng hồ chỉ.");
{
	const box = (x, y, w, h, t, fill = C.background2, col = C.text1) => {
		s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: HEX.blue, width: 1.25 }, rectRadius: 0.06 });
		tb(s, runs(t, { fontSize: 12, color: col }), { x: x + 0.05, y, w: w - 0.1, h, align: "center", valign: "middle" });
	};
	box(M, 1.35, 1.35, 0.7, "Quan sát o\n+ nhiễu z");
	box(2.2, 1.35, 1.35, 0.7, "Generator\n1 NFE");
	box(4.05, 1.05, 3.0, 0.6, "**Curve** Q(s): đi qua đâu, theo tiến độ s ∈ [0, 1]");
	box(4.05, 1.75, 3.0, 0.6, "**Clock** φ: tới bước h đã đi được bao xa");
	box(7.5, 1.35, 2.05, 0.7, "â_h = Q(φ_h)\n20 Hz, H = 16", HEX.blue, C.background1);
	arrow(s, 1.8, 1.7, 2.2, 1.7);
	arrow(s, 3.55, 1.7, 4.05, 1.35);
	arrow(s, 3.55, 1.7, 4.05, 2.05);
	arrow(s, 7.05, 1.35, 7.5, 1.7);
	arrow(s, 7.05, 2.05, 7.5, 1.7);
}
tb(s, paras([
	"**Curve** là “đường ray”: s = 0 đầu ray, s = 1 cuối ray. Nó không nói lúc nào tới đâu",
	"**Clock** nói ở bước h tay đang ở tiến độ φ_h trên ray",
	"Lệnh thực thi: đọc ray tại tiến độ đó, â_h = Q(φ_h)",
]), { x: M, y: 2.7, w: 5.0, h: 2.4 });
block(s, 5.75, 2.7, 3.8, 2.2, "Ví von", "Curve là **lộ trình** trên Google Maps; clock là cách **tài xế nhấn ga**. Cùng lộ trình, chạy nhanh đoạn thẳng, chậm ở khúc cua, không cần vẽ lại đường.", C.accent4, 14);

s = slide("Hình dung: đi hết một con đường trong 4 giây", "Ví dụ đời thường. Hàng 'đã đi được' chia cho 100 m chính là clock: 0,1 / 0,3 / 0,7 / 1.");
tb(s, runs("Bạn phải đi hết con đường 100 m trong đúng 4 giây. Có **hai câu hỏi tách rời**:", { fontSize: 14 }), { x: M, y: 1.0, w: 4.6, h: 0.55 });
tb(s, paras([
	{ t: "**Đi qua đâu?** Vẽ con đường trên bản đồ ⇒ !!curve!!", num: true },
	{ t: "**Mỗi giây đi bao xa?** Lập kế hoạch tốc độ ⇒ !!clock!!", num: true },
]), { x: M, y: 1.6, w: 4.6, h: 0.95 });
table(s, [
	["Giây", "1", "2", "3", "4"],
	["Kế hoạch đều (m)", "25", "25", "25", "25"],
	["Đã đi được", "25%", "50%", "75%", "100%"],
	["Chậm–nhanh–chậm (m)", "10", "20", "40", "30"],
	["Đã đi được", "10%", "30%", "70%", "100%"],
], { x: M, y: 2.65, w: 4.6, colW: [2.0, 0.65, 0.65, 0.65, 0.65], fs: 12, rowH: 0.34 });
{
	const P = (p) => 5.45 + (p / 100) * 3.9;
	const road = (y, label, pts, color) => {
		tb(s, label, { x: 5.3, y: y - 0.42, w: 4.2, h: 0.3, fontSize: 12, bold: true, color });
		s.addShape(pres.shapes.LINE, { x: P(0), y, w: 3.9, h: 0, line: { color: HEX.line, width: 5 } });
		pts.forEach((p, i) => {
			s.addShape(pres.shapes.OVAL, { x: P(p) - 0.08, y: y - 0.08, w: 0.16, h: 0.16, fill: { color } });
			tb(s, `${i} s`, { x: P(p) - 0.25, y: y + 0.1, w: 0.5, h: 0.22, fontSize: 10, color: C.accent6, align: "center" });
		});
	};
	road(1.5, "Kế hoạch đều", [0, 25, 50, 75, 100], C.accent1);
	road(2.4, "Chậm – nhanh – chậm", [0, 10, 30, 70, 100], C.accent2);
	arrow(s, P(0), 3.0, P(100) + 0.15, 3.0, HEX.slate);
	[0, 50, 100].forEach((m) => tb(s, `${m} m`, { x: P(m) - 0.3, y: 3.05, w: 0.6, h: 0.22, fontSize: 10, color: C.accent6, align: "center" }));
}
tb(s, paras([
	"**Cùng con đường**, chỉ khác **nhịp**: chấm đỏ dày ở hai đầu (chậm), thưa ở giữa (nhanh)",
	"Hàng “đã đi được” **chính là clock**: φ = (0,1; 0,3; 0,7; 1)",
], { fs: 13 }), { x: 5.3, y: 3.45, w: 4.25, h: 1.65 });

s = slide("Hai luật của clock = chia một chiếc bánh", "Softmax giống con dao chia bánh: miếng nào cũng có, chia hết cả bánh. Cộng dồn các miếng thì chỉ có tăng, nên clock tự động đơn điệu.");
tb(s, runs("Một kế hoạch tốc độ hợp lệ phải theo **hai luật**:", { fontSize: 14 }), { x: M, y: 1.0, w: 4.7, h: 0.35 });
tb(s, paras([
	{ t: "Mỗi giây phải **tiến lên một chút** (phần > 0)", num: true },
	{ t: "Cộng các phần = **đúng cả con đường** (tổng = 1)", num: true },
]), { x: M, y: 1.4, w: 4.7, h: 0.8 });
tb(s, runs("Giống **chia một chiếc bánh**: mỗi giây một miếng, miếng nào cũng có, cả bánh được chia hết.", { fontSize: 14 }), { x: M, y: 2.25, w: 4.7, h: 0.65 });
tb(s, paras([
	"Network xuất số tuỳ ý (có thể âm). **Softmax** là “con dao” biến chúng thành các miếng hợp lệ",
	"**Cộng dồn** các miếng = đã ăn bao nhiêu phần bánh = clock. Ăn thêm thì chỉ tăng: !!clock tự động đơn điệu!!",
]), { x: M, y: 2.95, w: 4.7, h: 2.15 });
{
	tb(s, "Các miếng bánh (PMF): mỗi giây đi bao nhiêu phần đường", { x: 5.35, y: 1.0, w: 4.2, h: 0.3, fontSize: 12, bold: true, color: C.text2, align: "center" });
	const X = (v) => 5.45 + v * 4.0;
	[[0, 0.1, HEX.softBlue, "0,1"], [0.1, 0.3, HEX.sky, "0,2"], [0.3, 0.7, HEX.red, "0,4"], [0.7, 1, HEX.blue, "0,3"]].forEach(([a, b, col, t]) => {
		s.addShape(pres.shapes.RECTANGLE, { x: X(a), y: 1.45, w: X(b) - X(a), h: 0.6, fill: { color: col }, line: { color: HEX.white, width: 1.5 } });
		tb(s, t, { x: X(a), y: 1.45, w: X(b) - X(a), h: 0.6, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
	});
	[[0, "0"], [0.1, "0,1"], [0.3, "0,3"], [0.7, "0,7"], [1, "1"]].forEach(([v, t]) => {
		s.addShape(pres.shapes.LINE, { x: X(v), y: 2.05, w: 0, h: 0.12, line: { color: HEX.ink, width: 1 } });
		tb(s, t, { x: X(v) - 0.25, y: 2.18, w: 0.5, h: 0.22, fontSize: 11, align: "center" });
	});
	tb(s, "Cộng dồn (CDF) = clock: 0; 0,1; 0,3; 0,7; 1", { x: 5.35, y: 2.45, w: 4.2, h: 0.3, fontSize: 12, bold: true, color: C.accent2, align: "center" });
	block(s, 5.6, 3.0, 3.95, 1.9, "Đúng như môn xác suất", "Các miếng bánh là một **PMF** (dương, tổng bằng 1). Clock là **CDF** của nó, và CDF thì luôn không giảm, đi từ 0 tới 1.", C.accent4, 14);
}

s = slide("Monotone clock trong một câu");
takeaway(s, M, 1.1, 9.1, 1.6, "Network vẽ **con đường** (curve) và **chia 100% con đường cho 15 khoảng thời gian** (clock). Vì mỗi khoảng luôn nhận một phần dương, tay robot **chỉ tiến, không lùi**; muốn nhanh hay chậm ở đâu thì chỉ cần chia lại các phần, không phải vẽ lại đường.");
feature(s, M, 3.0, 2.9, 1.5, "1", "Curve", "Đi qua đâu. Như bản đồ.");
feature(s, M + 3.1, 3.0, 2.9, 1.5, "2", "Clock", "Mỗi lệnh đã đi bao nhiêu phần. Như chân ga.");
feature(s, M + 6.2, 3.0, 2.9, 1.5, "3", "Lệnh", "Đọc bản đồ tại vị trí clock chỉ: â_h = Q(φ_h).", C.accent2);

s = slide("Từng bước: từ logits tới lệnh cho robot");
["Logits v (15 số tự do)", "Softmax: PMF", "+ sàn ε: w_j", "Cộng dồn: CDF φ_h", "Đọc ray: â_h = Q(φ_h)"].forEach((t, i) => {
	const w = 9.1 / 5, x = M + i * w;
	const shades = [HEX.navy, HEX.blue, "35609A", "3770AE", HEX.sky];
	s.addShape(i ? pres.shapes.CHEVRON : pres.shapes.PENTAGON, { x, y: 1.1, w: w + 0.05, h: 0.8, fill: { color: shades[i] } });
	tb(s, runs(t, { fontSize: 12, bold: true, color: C.background1 }), { x: x + (i ? 0.3 : 0.12), y: 1.1, w: w - 0.45, h: 0.8, align: "center", valign: "middle" });
});
tb(s, paras([
	{ t: "**1. Logits** v_0 … v_{14}: số thực bất kỳ, âm hay dương đều được", plain: true },
	{ t: "**2. Softmax**: π_j = exp(v_j) / Σ_i exp(v_i). Mỗi π_j > 0, tổng bằng 1: một phân phối trên 15 khoảng thời gian", plain: true },
	{ t: "**3. Sàn ε**: w_j = ε + (1 − 15ε)·π_j. Tổng vẫn bằng 1, nhưng không khoảng nào nhỏ hơn ε", plain: true },
], { fs: 13, gap: 8 }), { x: M, y: 2.15, w: 4.45, h: 2.95 });
tb(s, paras([
	{ t: "**4. Cộng dồn**: φ_0 = 0, φ_h = w_0 + … + w_{h−1}. Đây là CDF: bắt đầu ở 0, kết thúc ở 1, chỉ đi lên", plain: true },
	{ t: "**5. Đọc ray**: lệnh thứ h là điểm trên curve tại tiến độ φ_h. Curve và clock cùng đến từ một lần chạy network", plain: true },
], { fs: 13, gap: 8 }), { x: 5.1, y: 2.15, w: 4.45, h: 2.3 });
note(s, "Mọi bước đều khả vi, nên loss trên lệnh â_h truyền gradient ngược về cả logits v lẫn curve.", 5.1, 4.5, 4.45, 0.5);

s = slide("Monotone clock = CDF của một phân phối");
table(s, [
	["Xác suất", "Clock"],
	["PMF p_j ≥ 0, Σ_j p_j = 1", "w_j > 0, Σ_j w_j = 1"],
	["CDF F(k) = Σ_{j<k} p_j", "φ_h = Σ_{j<h} w_j"],
	["F không giảm, từ 0 tới 1", "0 = φ_0 < … < φ_{H−1} = 1"],
	["Phân phối đều", "Clock đều"],
	["KL(p ‖ đều)", "`clock_kl`"],
], { x: M, y: 1.05, w: 4.9, colW: [2.45, 2.45], fs: 12, rowH: 0.34, align: ["left", "left"] });
tb(s, paras([
	"15 khoảng thời gian chia nhau một “ngân sách tiến độ” bằng 1, như xác suất chia cho các kết cục",
	"Clock là CDF nên **luôn đơn điệu theo cấu trúc**: không cần loss nào phạt việc đi lùi",
], { fs: 13 }), { x: M, y: 3.25, w: 4.9, h: 1.85 });
keyEq(s, 5.6, 1.05, 3.95, 1.05, "w_j = ε + (1 − (H−1)ε)·softmax(v)_j", "softmax: PMF; sàn ε: mỗi khoảng > 0");
keyEq(s, 5.6, 2.25, 3.95, 0.95, "φ_h = Σ_{j<h} w_j", "CDF: cộng dồn các phần");
tb(s, paras([
	"Σ_j w_j = (H−1)ε + (1 − (H−1)ε) = 1 ⇒ φ_{H−1} = 1",
	"w_j ≥ ε > 0 ⇒ φ **tăng chặt**",
], { fs: 13 }), { x: 5.6, y: 3.4, w: 3.95, h: 1.6 });

s = slide("Vì sao softmax, và vì sao cần sàn ε?");
tb(s, runs("Cần ba tính chất cho các phần tiến độ w_j:", { fontSize: 14, bold: true }), { x: M, y: 1.0, w: 4.9, h: 0.3 });
tb(s, paras([
	{ t: "w_j > 0: không lùi (clock tăng)", num: true },
	{ t: "Σ_j w_j = 1: chunk đi hết ray, từ s = 0 tới s = 1", num: true },
	{ t: "Khả vi, để học bằng gradient", num: true },
], { fs: 13, gap: 3 }), { x: M, y: 1.35, w: 4.9, h: 1.0 });
table(s, [
	["Cách lấy w từ v", "> 0", "tổng = 1", "khả vi"],
	["dùng thẳng v", "!!✗!!", "!!✗!!", "✓"],
	["ReLU(v) / Σ", "!!≥ 0!!", "✓", "gradient = 0 khi v < 0"],
	["v² / Σ", "!!≥ 0!!", "✓", "✓"],
	["**softmax**", "✓", "✓", "✓"],
], { x: M, y: 2.45, w: 4.9, colW: [1.5, 0.7, 0.9, 1.8], fs: 12, rowH: 0.32 });
note(s, "Softmax là cách quen thuộc nhất để biến số thực bất kỳ thành một phân phối xác suất.", M, 4.2, 4.9, 0.45);
tb(s, runs("Vì sao thêm sàn ε?", { fontSize: 14, bold: true }), { x: 5.6, y: 1.0, w: 3.95, h: 0.3 });
tb(s, paras([
	"Softmax cho π_j > 0, nhưng có thể nhỏ tới 10^{−9}: hai lệnh liền nhau gần như trùng nhau, robot **đứng yên** một nhịp",
	"ε giữ cho mỗi khoảng ít nhất một phần tiến độ ⇒ φ **tăng chặt**",
	"Kiểm tra tổng (H = 16): Σ_j w_j = 15ε + (1 − 15ε)·1 = 1",
	"SECD dùng ε = 10^{−4}: sàn chỉ chiếm 0,15% tiến độ",
], { fs: 13 }), { x: 5.6, y: 1.35, w: 3.95, h: 3.75 });

s = slide("Ví dụ: chunk 5 bước, 4 khoảng thời gian", "Chính là ví dụ con đường 100 m. Logit = log của phần tiến độ.");
table(s, [
	["Khoảng", "0→1", "1→2", "2→3", "3→4"],
	["logit v_j", "−2,30", "−1,61", "−0,92", "−1,20"],
	["PMF w_j", "0,10", "0,20", "!!0,40!!", "0,30"],
	["CDF φ sau khoảng", "0,10", "0,30", "0,70", "1,00"],
], { x: M, y: 1.05, w: 4.7, colW: [1.7, 0.75, 0.75, 0.75, 0.75], fs: 12, rowH: 0.34 });
tb(s, paras([
	"Khoảng đầu chỉ đi 10% đường ray (**chậm**); khoảng 2→3 đi 40% (**nhanh nhất**)",
	"Mọi logit bằng nhau ⇒ mỗi khoảng 0,25: clock đều, tức chunk thông thường",
	"Chỉnh **một** logit là dời tiến độ giữa các khoảng; điểm đầu và cuối không đổi",
], { fs: 13 }), { x: M, y: 2.6, w: 4.7, h: 2.1 });
note(s, "Ví dụ bỏ qua sàn ε; w = softmax(v) với v = log w.", M, 4.75, 4.7, 0.3);
lineChart(s, 5.3, 1.0, 4.25, 4.1, ["0", "1", "2", "3", "4"], [
	{ name: "CDF φₕ (clock)", values: [0, 0.1, 0.3, 0.7, 1] },
	{ name: "Clock đều", values: [0, 0.25, 0.5, 0.75, 1] },
], [HEX.red, HEX.slate], { xTitle: "bước h", yTitle: "tiến độ φ", min: 0, max: 1, unit: 0.25, fmt: "0.00", name: "Clock chart" });

s = slide("Đọc ray tại clock: ví dụ số đầy đủ", "Cùng một con đường 27 cm. Clock học được đi chậm lúc đầu, nhanh ở giữa, rồi phanh lại.");
tb(s, runs("Ray 1 chiều (vị trí tay, cm), nối thẳng giữa các điểm:\nQ(0; 0,25; 0,5; 0,75; 1) = (0; 10; 20; 25; 27)\nVí dụ đọc: Q(0,3) = 10 + (0,05/0,25)·(20 − 10) = 12", { fontSize: 13 }), { x: M, y: 1.0, w: 4.8, h: 1.1 });
table(s, [
	["Bước h", "0", "1", "2", "3", "4"],
	["clock đều φ_h", "0", ",25", ",50", ",75", "1"],
	["lệnh Q(φ_h) (cm)", "0", "10", "20", "25", "27"],
	["quãng mỗi bước", "", "10", "10", "5", "2"],
	["clock học được φ_h", "0", ",10", ",30", ",70", "1"],
	["lệnh Q(φ_h) (cm)", "0", "4", "12", "24", "27"],
	["quãng mỗi bước", "", "4", "8", "!!12!!", "3"],
], { x: M, y: 2.25, w: 4.8, colW: [1.8, 0.6, 0.6, 0.6, 0.6, 0.6], fs: 11, rowH: 0.3 });
lineChart(s, 5.45, 1.0, 4.1, 2.75, ["0", "1", "2", "3", "4"], [
	{ name: "Clock đều", values: [0, 10, 20, 25, 27] },
	{ name: "Clock học được", values: [0, 4, 12, 24, 27] },
], [HEX.slate, HEX.red], { xTitle: "bước h", yTitle: "vị trí (cm)", min: 0, max: 30, unit: 10, name: "Decode chart" });
tb(s, paras([
	"**Cùng ray**, cùng điểm đầu (0) và cuối (27 cm)",
	"Chỉ **nhịp** khác: khởi động chậm, tăng tốc ở giữa, rồi phanh lại",
], { fs: 13 }), { x: 5.45, y: 3.85, w: 4.1, h: 1.25 });

s = slide("Nếu clock không đơn điệu thì sao?");
tb(s, runs("Giả sử network xuất thẳng clock, không qua softmax và cộng dồn, rồi đọc cùng ray như slide trước:", { fontSize: 14 }), { x: M, y: 1.0, w: 4.8, h: 0.75 });
keyEq(s, M, 1.85, 4.8, 0.85, "φ = (0; 0,4; 0,2; 0,7; 1) ⇒ Q(φ) = (0; 16; 8; 24; 27) cm");
tb(s, paras([
	"Tay tiến 16 cm, !!lùi 8 cm!!, rồi tiến 16 cm, trong 0,15 s",
	"Ở 20 Hz đây là rung giật; khi đang nắm vật thì có thể làm rơi vật",
	"Demo không bao giờ làm vậy, nên network phải tốn dữ liệu để học “đừng lùi”",
], { fs: 13 }), { x: M, y: 2.85, w: 4.8, h: 2.25 });
lineChart(s, 5.45, 1.0, 4.1, 3.0, ["0", "1", "2", "3", "4"], [
	{ name: "Clock đơn điệu", values: [0, 4, 12, 24, 27] },
	{ name: "Clock không đơn điệu", values: [0, 16, 8, 24, 27] },
], [HEX.red, HEX.amber], { xTitle: "bước h", yTitle: "vị trí (cm)", min: 0, max: 30, unit: 10, name: "Non-monotone chart" });
note(s, "Với CDF, chuyện này không thể xảy ra: lùi trên ray cần một khoảng có phần tiến độ âm, mà softmax không cho số âm.", 5.45, 4.15, 4.1, 0.7);

s = slide("Vì sao đơn điệu, và vì sao có thể tốt hơn");
[
	["1", "Không đi lùi", "φ chỉ tăng nên tay đi đúng thứ tự trên ray: không tới gần vật, lùi lại, rồi tới lại.", C.accent1],
	["2", "Nhịp là núm riêng", "Muốn nhanh hơn chỉ cần dời các miếng của PMF; curve giữ nguyên.", C.accent1],
	["3", "Đồng hồ chung", "Cùng φ_h cho cánh tay và gripper: tay chậm lại thì gripper cũng chậm theo.", C.accent1],
	["4", "Không mất gì", "Clock đều là trường hợp riêng; 20 Hz, H, k và 1 NFE giữ nguyên.", C.accent1],
	["5", "Gradient rõ nghĩa", "Sai số dọc ray (“lẽ ra đi xa hơn”) dạy clock; sai số lệch sang bên dạy curve.", C.accent1],
	["!", "Nhưng", "Không mở rộng những gì policy làm được: chỉ là một **thiên kiến cấu trúc**. Có giúp hay không phải đo.", C.accent2],
].forEach(([n, t, d, col], i) => feature(s, M + (i % 3) * 3.1, 1.05 + Math.floor(i / 3) * 2.05, 2.9, 1.9, n, t, d, col));

s = slide("Vì sao phải neo: một chunk, nhiều cách tách", "Nếu chỉ so lệnh cuối cùng thì có vô số cặp curve và clock cho cùng kết quả, nên clock có thể vô nghĩa.");
tb(s, runs("Lấy ψ(s) = s² (tăng trên [0, 1]) và đặt Q'(s) = Q(√s), φ'_h = φ_h². Khi đó Q'(φ'_h) = Q(φ_h): **cùng một chuỗi lệnh**.", { fontSize: 14 }), { x: M, y: 1.0, w: 4.9, h: 1.05 });
table(s, [
	["h", "0", "1", "2", "3", "4"],
	["φ_h (cặp 1)", "0", ",10", ",30", ",70", "1"],
	["φ'_h = φ_h² (cặp 2)", "0", ",01", ",09", ",49", "1"],
	["lệnh (cả hai, cm)", "0", "4", "12", "24", "27"],
], { x: M, y: 2.2, w: 4.9, colW: [1.9, 0.6, 0.6, 0.6, 0.6, 0.6], fs: 12, rowH: 0.34 });
block(s, 5.6, 1.05, 3.95, 3.0, "Hệ quả", paras([
	"Loss chỉ nhìn lệnh â_h thì không phân biệt được hai cặp",
	"Network có thể dồn hết nhịp vào curve, để clock đứng yên ở clock đều: clock tồn tại nhưng **vô nghĩa**",
	"Phù hợp với ablation của SECD: clock không căn chỉnh (C) gần như không hơn drifting thuần (A)",
], { fs: 13 }), C.accent2);
note(s, "Cách chữa: chọn một quy ước cho “tiến độ” và kéo clock về quy ước đó (slide sau).", 5.6, 4.2, 3.95, 0.5);

s = slide("Neo bằng demo: tiến độ = quãng đường đã đi", "Clock demo là tỉ lệ quãng đường demo đã đi. Demo chậm lại khi sắp nắm nên clock demo phẳng dần ở cuối.");
tb(s, paras([
	"**Quy ước của SECD:** tiến độ của demo là **tỉ lệ quãng đường đã đi**. Quãng đường mỗi khoảng, chuẩn hoá, lại là một PMF: r_h = ‖N(a*_{h+1}) − N(a*_h)‖, w*_h ∝ r_h + η",
	"N: chuẩn hoá theo thống kê dataset để góc khớp và gripper cùng thang đo. η > 0: demo đứng yên vẫn có tiến độ xác định",
	"Clock demo φ* là CDF của PMF đó; L_{clock} kéo CDF dự đoán về CDF demo",
], { fs: 13 }), { x: M, y: 1.0, w: 4.9, h: 4.1 });
block(s, 5.6, 1.05, 3.95, 3.3, "Ví dụ: demo 1 chiều, 5 bước", "", C.accent1);
table(s, [
	["vị trí", "0→0,5", "→1,0", "→1,2", "→1,3"],
	["r_h", "0,5", "0,5", "0,2", "0,1"],
	["w*_h", ",38", ",38", ",15", ",08"],
	["φ*", ",38", ",77", ",92", "1,00"],
], { x: 5.75, y: 1.55, w: 3.65, colW: [0.85, 0.7, 0.7, 0.7, 0.7], fs: 11, rowH: 0.3 });
tb(s, runs("Demo chậm lại ở cuối (sắp nắm): hai khoảng cuối chỉ chiếm 23% tiến độ.", { fontSize: 13 }), { x: 5.75, y: 2.9, w: 3.65, h: 1.3 });
note(s, "Quy ước theo thay đổi của lệnh đã chuẩn hoá, không phải tiến độ ngữ nghĩa của nhiệm vụ.", 5.6, 4.45, 3.95, 0.5);

s = slide("Huấn luyện, nói đơn giản", "Ba loss là ba câu hỏi so với demo. Lúc chạy trên robot thì không cần demo.");
tb(s, runs("Khi học, mỗi chunk được so với demo theo ba câu hỏi:", { fontSize: 14 }), { x: M, y: 1.0, w: 9.1, h: 0.3 });
table(s, [
	["Loss", "Câu hỏi", "Ví dụ"],
	["L_{drift}", "Chuỗi **lệnh** sinh ra có giống demo không?", "lệnh 0, 4, 12, 24, 27 cm so với lệnh demo"],
	["L_{clock}", "**Cách chia quãng đường** có giống demo không?", "demo chia 38%, 38%, 15%, 8%"],
	["L_{curve}", "**Con đường** có giống đường demo không?", "so vị trí tại 0%, 25%, …, 100%"],
], { x: M, y: 1.4, w: 9.1, colW: [1.3, 4.0, 3.8], fs: 13, rowH: 0.42, align: ["left", "left", "left"] });
tb(s, paras([
	"L_{drift} một mình chỉ nhìn **lệnh cuối cùng**, nên không biết nhịp nằm ở clock hay curve. Hai loss căn chỉnh nói rõ: **nhịp thuộc về clock**",
	"Lúc chạy trên robot: **không cần demo**. Network tự sinh curve và clock trong một lần chạy",
]), { x: M, y: 3.25, w: 9.1, h: 1.5 });
note(s, "Công thức đầy đủ và đạo hàm của clock: xem Phụ lục ở cuối.", M, 4.8, 9.1, 0.3);

s = slide("Kết quả SECD trên robot thật");
table(s, [
	["Phương pháp", "NFE", "Cup Place", "Fold (phẳng)", "Fold (nhàu)", "Băng chuyền", "TB"],
	["DP", "16", "**98**", "**74**", "30", "0", "50,5"],
	["OneDP", "1", "71", "38", "22", "31", "40,5"],
	["Native Drifting", "1", "83", "48", "26", "56", "53,3"],
	["SECD", "1", "95", "68", "**54**", "**91**", "**77,0**"],
	["Clock cố định", "1", "–", "–", "–", "79", "–"],
], { x: M, y: 1.05, w: 9.1, colW: [2.1, 0.8, 1.2, 1.3, 1.3, 1.4, 1.0], fs: 13, rowH: 0.36 });
note(s, "Robot thật, suy luận trên NVIDIA Thor. Tỉ lệ thành công (%), SECD Bảng I và ablation băng chuyền 16 m/phút.", M, 3.3, 9.1, 0.3);
tb(s, paras([
	"Lợi lớn nhất ở hai nhiệm vụ có hạn chót: băng chuyền +35 điểm, gấp áo nhàu +28 điểm so với Native Drifting",
	"RoboMimic (state): trung bình 0,94 so với 0,91 của Native Drifting; Transport 0,78 so với 0,68",
]), { x: M, y: 3.7, w: 9.1, h: 1.4 });

s = slide("Đọc kỹ: phần nào của SECD thực sự giúp?");
tb(s, runs("**Băng chuyền 16 m/phút**", { fontSize: 14 }), { x: M, y: 1.0, w: 4.9, h: 0.3 });
[["79%", "▲ +23", "clock cố định so với Native Drifting (56%)"], ["91%", "▲ +12", "SECD đầy đủ so với clock cố định"]].forEach(([v, d, l], i) => {
	const x = M + i * 2.5;
	card(s, x, 1.4, 2.35, 1.5);
	tb(s, v, { x: x + 0.15, y: 1.48, w: 2.05, h: 0.5, fontSize: 28, bold: true, color: C.text2 });
	tb(s, d, { x: x + 0.15, y: 2.0, w: 2.05, h: 0.28, fontSize: 14, bold: true, color: C.accent4 });
	tb(s, l, { x: x + 0.15, y: 2.3, w: 2.05, h: 0.55, fontSize: SIZE.caption, color: C.accent6 });
});
note(s, "Với L = H, “clock cố định + curve target” chính là drifting + action MSE.", M, 3.0, 4.9, 0.4);
tb(s, runs("**Transport (Bảng III, Best / Final)**\nA drifting ,68/,58 · B đều + MSE ,74/,60\nC SECD không căn chỉnh ,70/,56 · D SECD ,78/,68", { fontSize: 13 }), { x: M, y: 3.45, w: 4.9, h: 1.0 });
block(s, 5.6, 1.05, 3.95, 3.4, "Nhận xét", paras([
	"Phần lớn mức tăng trên băng chuyền đến từ **MSE và tham số hoá đầu ra**, không phải từ clock",
	"Clock học được **không căn chỉnh** (C) gần như không hơn drifting thuần (A)",
	"Chỉ một tốc độ băng chuyền; khoảng tin cậy theo lượt thử, không theo seed",
], { fs: 13 }), C.accent2);
note(s, "⇒ Cần tách từng thành phần, trên một policy khác và nhiều tốc độ.", 5.6, 4.55, 3.95, 0.45);

// ================================================================ 4. Clock-DEM
section("03", "Cải tiến của tôi: Clock-DEM", "SECD trên DEM / MeanFlow một bước");

s = slide("Nền: DEM và các thay đổi trước đó");
block(s, M, 1.05, 4.4, 3.3, "DEM (Decoupled Embodiment Model)", paras([
	"Thị giác DINOv3 ConvNeXt-B, ngôn ngữ NeoBERT (đóng băng), đầu hành động **MeanFlow**: chunk 16 bước trong 1 lần chạy",
	"Khác SECD: SECD dùng U-Net và **drifting**; DEM dùng transformer và **MeanFlow**, mục tiêu cần JVP qua đầu ra",
], { fs: 13 }));
tb(s, runs("**Đã thêm trước Clock-DEM**", { fontSize: 14 }), { x: 5.15, y: 1.05, w: 4.4, h: 0.3 });
tb(s, paras([
	"`global_conditioning`: lệnh và trạng thái vào mọi block qua AdaLN, khởi tạo 0 nên bước 0 là head gốc",
	"LR thấp + warmup: `meanflow_mse` hết spike (12 554 → 1,9)",
	"Lịch sử hành động (TEMPO), che camera (M3), nhiễu cố định và temporal ensemble khi rollout",
], { fs: 13 }), { x: 5.15, y: 1.4, w: 4.4, h: 3.0 });
note(s, "Mọi lựa chọn Clock-DEM đều tắt mặc định (`action_param=velocity` là bài báo DEM), bật bằng cờ `--policy.*`.", M, 4.55, 9.1, 0.45);

s = slide("Năm cải tiến");
[
	["1", "x-prediction", "Trong MeanFlow: mẫu một bước đúng bằng chunk được giải mã; objective của `dem` giữ nguyên.", C.accent1],
	["2", "Curve B-spline bậc 3", "L = 12 chọn từ dữ liệu; head giữ nguyên H action token.", C.accent1],
	["3", "Clock 5 nút", "Trơn hơn clock tự do 15 bậc, khởi đầu đều, ba chế độ.", C.accent1],
	["4", "Loss mẫu 1 bước", "MSE và căn chỉnh trên mẫu từ nhiễu mới, đúng thứ robot thực thi.", C.accent2],
	["5", "Công cụ để bác bỏ", "Thay clock lúc suy luận, clock chung, đầu vào tốc độ băng chuyền.", C.accent2],
	["✓", "Kiểm thử", "7 test `test_curve_clock.py` qua, gồm JVP đi qua clock.", C.accent4],
].forEach(([n, t, d, col], i) => feature(s, M + (i % 3) * 3.1, 1.05 + Math.floor(i / 3) * 2.05, 2.9, 1.9, n, t, d, col));

s = slide("Cải tiến 1: x-prediction trong MeanFlow");
tb(s, runs("SECD tính loss drifting trên action đã giải mã; MeanFlow lại học **vận tốc trung bình** u(z, r, t). Cầu nối:", { fontSize: 14 }), { x: M, y: 1.0, w: 5.0, h: 0.75 });
keyEq(s, M, 1.85, 5.0, 0.95, "u = (z − x̂) / max(t, t_{floor}),   x̂ = decode(z, r, t)", "`CurveClockHead.forward`");
tb(s, paras([
	"Mục tiêu MeanFlow của `dem` giữ **nguyên**",
	"Mẫu một bước z − u(z, 0, 1) = x̂ **chính xác**: thứ được giải mã là thứ được thực thi",
	"x-prediction của pixel MeanFlow (như SOAR cho action)",
], { fs: 13 }), { x: M, y: 2.95, w: 5.0, h: 2.15 });
block(s, 5.75, 1.05, 3.8, 1.15, "`action_param=action`", "Head xuất thẳng x̂ ∈ ℝ^{H×A}.");
block(s, 5.75, 2.4, 3.8, 1.15, "`action_param=curve`", "Head xuất curve, x̂_h = Q(φ_h).");
note(s, "Mọi phép tính viết bằng phép toán từng phần tử để JVP của MeanFlow đi qua clock và spline.", 5.75, 3.7, 3.8, 0.6);

s = slide("Cải tiến 2: curve B-spline bậc 3");
tb(s, paras([
	"SECD: basis tuyến tính từng đoạn, L = H hệ số",
	"Clock-DEM: B-spline bậc 3 đều, L = 12 điểm điều khiển: curve trơn, Q' liên tục cho tín hiệu clock",
	"Head **không** xuất C: nó xuất curve lấy mẫu tại H tiến độ đều S; một ma trận bình phương tối thiểu cố định đưa về C",
], { fs: 13 }), { x: M, y: 1.0, w: 5.1, h: 2.7 });
block(s, 5.8, 1.05, 3.75, 2.55, "Chọn L từ dữ liệu", paras([
	{ t: "Tái tạo chunk 16 bước với sai số max p99 ≤ 0,1σ dưới clock demo cần:", plain: true },
	"**12** điểm cho Franka (SWEEP-Bench)",
	"**8** điểm cho NexArm",
], { fs: 13 }), C.accent4);
keyEq(s, M, 3.85, 9.1, 1.2, "C = M·S,   M = B(s_{đều})^{+} ∈ ℝ^{L×H},   x̂_h = B(φ_h)·C", "Head giữ nguyên H action token, attention và AdaLN không đổi; với clock đều, giải mã chỉ là phép chiếu lên không gian spline.");

s = slide("Cải tiến 3: clock trơn, khởi đầu đều, ba chế độ");
tb(s, paras([
	"**Ít nút:** K = 5 logits nội suy tuyến tính lên H − 1 = 15, rồi softmax + sàn ε như SECD. Clock tự do 15 bậc làm chunk !!giật hơn demo!! trong thử CPU",
	"**Khởi đầu đều:** logits đọc từ action token qua phép chiếu khởi tạo 0 ⇒ bước 0 là clock đều, tức mô hình `action`",
	"**Ba chế độ** `clock=`:",
	{ t: "`uniform`: không clock (đối chứng)", sub: true },
	{ t: "`global`: một clock chung cho mọi quan sát", sub: true },
	{ t: "`conditioned`: clock dự đoán từ quan sát", sub: true },
], { fs: 13, gap: 4 }), { x: M, y: 1.0, w: 4.9, h: 4.1 });
lineChart(s, 5.5, 1.0, 4.05, 3.6, steps16, [
	{ name: "5 nút (trơn)", values: cum([0.4, 0.4, 0.5, 0.7, 1.0, 1.3, 1.6, 1.6, 1.5, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7]) },
	{ name: "15 nút tự do", values: cum([0.2, 0.7, 0.2, 0.9, 0.4, 1.6, 0.7, 2.0, 0.9, 1.9, 0.8, 1.5, 0.6, 1.1, 0.5]) },
	{ name: "đều", values: uniform16 },
], [HEX.blue, HEX.red, HEX.slate], { xTitle: "bước h", yTitle: "tiến độ φ", min: 0, max: 1, unit: 0.25, fmt: "0.00", name: "Knot clock chart" });
note(s, "Minh hoạ: cả hai đều đơn điệu, nhưng tốc độ của clock tự do nhảy giữa các bước.", 5.5, 4.65, 4.05, 0.45);

s = slide("Cải tiến 4: loss trên mẫu một bước");
tb(s, runs("Mỗi batch thêm một lượt chạy từ **nhiễu mới** với r = 0, t = 1, đúng mẫu mà robot sẽ thực thi:", { fontSize: 14 }), { x: M, y: 1.0, w: 9.1, h: 0.5 });
table(s, [
	["Cờ", "Loss", "Vai trò"],
	["`action_mse_weight`", "‖x̂ − A*‖²", "kéo mẫu về demo (biến thể B của SECD)"],
	["`clock_align_weight`", "(φ_h − φ*_h)²", "căn chỉnh clock theo độ dài cung demo"],
	["`curve_align_weight`", "‖Q(s_j) − Q*(s_j)‖²", "căn chỉnh curve tại tiến độ đều"],
], { x: M, y: 1.6, w: 9.1, colW: [2.7, 2.2, 4.2], fs: 13, rowH: 0.4, align: ["left", "left", "left"] });
tb(s, paras([
	"Tách được từng thành phần: MSE bật được mà không cần curve; căn chỉnh chỉ bật khi có clock",
	"Log thêm `clock_kl` (KL của clock so với clock đều; 0 là đều) để thấy clock có thực sự rời đường chéo không",
]), { x: M, y: 3.4, w: 9.1, h: 1.7 });

s = slide("Cải tiến 5: công cụ để bác bỏ");
block(s, M, 1.05, 4.45, 3.4, "Clock có phụ thuộc quan sát không?", paras([
	"`clock_override=uniform`: thay clock học được bằng clock đều **lúc suy luận**",
	"`clock_override=demo_mean`: thay bằng clock demo trung bình (lưu trong checkpoint)",
	"`clock=global`: một clock chung cho mọi quan sát",
], { fs: 13 }));
block(s, 5.1, 1.05, 4.45, 3.4, "Cho policy thấy tốc độ băng chuyền", paras([
	"`env_state_as_proprio`: nối `observation.environment_state` (tốc độ mã hoá (|v| − 0,25)/0,15) vào trạng thái head đọc",
	"Arm `e0n` (không có tốc độ) đo xem thông tin tốc độ đáng bao nhiêu",
], { fs: 13 }));
note(s, "Công cụ để bác bỏ, không chỉ để thắng. Nếu thay thế không làm giảm thành công, lợi ích không đến từ việc “thích nghi nhịp”.", M, 4.6, 9.1, 0.4);

s = slide("Quan sát từ dữ liệu: tốc độ nằm ở đâu?");
tb(s, runs("1 200 demo SWEEP-Bench (băng chuyền 0,10–0,40 m/s, hai chiều), tương quan theo từng họ nhiệm vụ:", { fontSize: 14 }), { x: M, y: 1.0, w: 9.1, h: 0.5 });
table(s, [
	["Đại lượng so với tốc độ băng chuyền", "Tương quan r"],
	["Thời lượng episode", "−0,71 đến −0,94"],
	["Độ dài cung cả episode", "|r| ≤ 0,3 (trừ FruitDrop +0,67)"],
	["Độ dài cung mỗi chunk", "≈ +0,5"],
	["KL clock demo so với đều; tiến độ tại điểm replan", "≤ 0,17 (trừ HexSocket 0,39; 0,46)"],
], { x: M, y: 1.55, w: 9.1, colW: [5.3, 3.8], fs: 13, rowH: 0.33 });
takeaway(s, M, 3.4, 9.1, 1.55, "Tốc độ nằm ở **nhịp**, nhưng không ở **hình dạng clock bên trong chunk**: thứ thay đổi là chunk phủ **bao nhiêu** quãng đường, điều mà một clock luôn kết thúc ở 1 không biểu diễn được.", 14);

// ================================================================ 5. experiments
section("04", "Thí nghiệm", "Thang ablation Clock-DEM trên SWEEP-Bench");

s = slide("Thiết kế: mỗi bậc thêm đúng một thành phần");
table(s, [
	["Arm", "Cờ thêm vào `base.yaml`"],
	["`e0n`", "không có tốc độ băng chuyền"],
	["`e0`", "vận tốc (bài báo DEM)"],
	["`e1`", "`action_param=action`"],
	["`e2`", "`e1` + `action_mse_weight=1`"],
	["`e3`", "curve 12 điểm, clock đều + MSE"],
	["`e4a`", "`e3` + `clock=conditioned` (5 nút)"],
	["`e4b`", "`e4a` + căn chỉnh clock và curve"],
	["`e4g`", "`e4b` với `clock=global`"],
], { x: M, y: 1.05, w: 4.7, colW: [0.8, 3.9], fs: 12, rowH: 0.36, align: ["left", "left"] });
labelBox(s, 5.4, 1.05, 4.15, 0.85, "Q1", "`e0`→`e2`: x-prediction và MSE có giúp DEM?");
labelBox(s, 5.4, 2.05, 4.15, 0.85, "Q2", "`e3`→`e4`: clock học được có hơn clock đều **cùng loss**?");
labelBox(s, 5.4, 3.05, 4.15, 0.85, "Q3", "`e4` vs `e4g`, override: clock có phụ thuộc quan sát?");
note(s, "Một hiệu ứng được tính khi chênh lệch gộp qua **3 seed** ≥ 5 điểm và **cùng dấu** ở mọi seed.", 5.4, 4.05, 4.15, 0.6);

s = slide("Giao thức và trạng thái");
tb(s, paras([
	{ t: "**Dữ liệu và huấn luyện**", plain: true },
	"6 nhiệm vụ SWEEP-Bench, 200 demo mỗi nhiệm vụ, 103 005 khung hình ở 20 fps",
	"DEM head `small`, 224 px, camera ngoài + cổ tay, EMA 0,999, 60k bước, batch 32",
	{ t: "**Đánh giá**", plain: true },
	"5 nhiệm vụ × (0,10 / 0,20 / 0,30 / 0,40 m/s + đứng yên) × 20 episode, seed 1000",
	"Mốc: planbind 18,5% (không tốc độ), 33,0% (có tốc độ)",
], { fs: 13 }), { x: M, y: 1.0, w: 4.8, h: 4.1 });
tb(s, runs("**Trạng thái (01/12/2026)**", { fontSize: 14 }), { x: 5.6, y: 1.0, w: 3.95, h: 0.3 });
[[true, "Code Clock-DEM, 7 test `test_curve_clock.py` qua"], [true, "Script `run.sh`, `serve_policy.py`, `summarize.sh`"],
	[false, "Vòng A: 1 seed, sàng lọc"], [false, "3 seed cho các bậc qua sàng lọc"], [false, "`e4g`, chỉ khi `e4` thắng `e3`"]].forEach(([done, t], i) => {
	const y = 1.45 + i * 0.55;
	s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.6, y: y + 0.05, w: 0.28, h: 0.28, rectRadius: 0.04, fill: { color: done ? C.accent4 : C.background1 }, line: { color: done ? HEX.green : HEX.slate, width: 1 } });
	if (done) tb(s, "✓", { x: 5.6, y: y + 0.05, w: 0.28, h: 0.28, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
	tb(s, t, { x: 6.0, y, w: 3.55, h: 0.45, fontSize: 13, valign: "middle" });
});
note(s, "Chưa có kết quả tỉ lệ thành công.", 5.6, 4.3, 3.95, 0.3);

s = slide("Tóm tắt");
tb(s, paras([
	"**SECD:** tách chunk thành curve theo tiến độ và clock đơn điệu, căn chỉnh bằng độ dài cung demo; 91% trên băng chuyền",
	"**Nhưng:** clock cố định + MSE đã đạt 79%, và clock không căn chỉnh gần như không giúp, nên cần tách thành phần",
	"**Clock-DEM, cải tiến của tôi:**",
	{ t: "Curve + clock trong **MeanFlow** qua x-prediction; mẫu một bước bằng chunk giải mã", sub: true },
	{ t: "Curve **B-spline bậc 3**, L = 12 chọn từ dữ liệu; clock **5 nút**, khởi đầu đều, ba chế độ", sub: true },
	{ t: "Loss trên **mẫu một bước từ nhiễu mới**; công cụ bác bỏ và đầu vào tốc độ băng chuyền", sub: true },
	"**Câu hỏi mở:** tốc độ đổi !!quãng đường mỗi chunk!!, không đổi hình dạng clock; clock có điểm cuối cố định có thể là giới hạn",
], { fs: 14, gap: 5 }), { x: M, y: 1.0, w: 9.1, h: 4.1 });

s = slide("Tài liệu tham khảo");
tb(s, paras([
	"[1] Z. Dong et al. Shared Execution-Clock Drifting Policy for Dynamic Precision Manipulation. arXiv:2609.23305, 2026.",
	"[2] Apollo Lab, Yale. Decoupled Embodiment Model (DEM). github.com/Apollo-Lab-Yale/decoupled-embodiment-model",
	"[3] Z. Geng, M. Deng, X. Bai, J. Z. Kolter, K. He. Mean flows for one-step generative modeling. NeurIPS, 2025.",
	"[4] M. Deng, H. Li, T. Li, Y. Du, K. He. Generative modeling via drifting. arXiv:2602.04770, 2026.",
	"[5] T. Z. Zhao, V. Kumar, S. Levine, C. Finn. Learning fine-grained bimanual manipulation with low-cost hardware (ACT). RSS, 2023.",
	"[6] C. Chi et al. Diffusion Policy: visuomotor policy learning via action diffusion. IJRR, 2025.",
	"[7] A. J. Ijspeert et al. Dynamical movement primitives. Neural Computation, 2013.",
	"[8] T. Rhodes, D. D. Lee. TimewarpVAE. arXiv:2310.16027, 2023.",
	"[9] SWEEP-Bench, Damin3927/SWEEP-Bench.",
], { fs: 11, bullet: false, gap: 5 }), { x: M, y: 1.0, w: 9.1, h: 4.1 });

s = pres.addSlide({ masterName: "VIN_CLOSING", sectionTitle: sec });
s.addText("Xin cảm ơn!", { placeholder: "title" });
s.addText("Câu hỏi và thảo luận", { placeholder: "subtitle" });

// ================================================================ appendix
sec = "Phụ lục";
pres.addSection({ title: sec });
s = slide("Phụ lục: mục tiêu huấn luyện đầy đủ của SECD");
keyEq(s, M, 1.05, 9.1, 1.15, "L = L_{drift} + λ_φ·(1/(H−2))·Σ_h (φ_h − φ*_h)² + λ_Q·(1/(J·d_a))·Σ_j ‖Q(s_j) − Q*(s_j)‖²", "SECD, Eq. 12; λ_φ = λ_Q = 1. Số hạng thứ hai: CDF so với CDF demo; thứ ba: ray so với ray demo.");
tb(s, paras([
	"L_{drift}: loss của mô hình sinh (drifting) trên chunk đã giải mã â_h = Q(φ_h), nên gradient chảy vào cả curve lẫn clock",
	"Tín hiệu cho clock: ∂L/∂v_j ∝ −Σ_h ⟨Q'(φ_h), V_h⟩ · ∂φ_h/∂v_j",
	{ t: "Chỉ phần trường drift V_h **dọc tiếp tuyến** Q' của ray mới dạy clock; trên đoạn ray đứng yên, clock chỉ học được từ L_{clock}", sub: true },
	"Lúc chạy: một mẫu nhiễu sinh cả curve lẫn clock, không cần demo",
], { fs: 14 }), { x: M, y: 2.4, w: 9.1, h: 2.7 });

s = slide("Phụ lục: một logit thay đổi clock thế nào?");
tb(s, runs("Đạo hàm của clock theo logit v_j (SECD, Eq. 16):", { fontSize: 14 }), { x: M, y: 1.0, w: 4.9, h: 0.5 });
keyEq(s, M, 1.55, 4.9, 1.0, "∂φ_h/∂v_j = α·π_j·(𝟏{j < h} − φ^{π}_{h})", "α = 1 − (H−1)ε; φ^{π}_{h}: CDF của softmax tại bước h");
tb(s, paras([
	"Điểm **trước** khoảng j (h ≤ j): đạo hàm ≤ 0, lùi về",
	"Điểm **sau** khoảng j (h > j): đạo hàm ≥ 0, tiến lên",
	"Hai đầu (φ^{π}_{0} = 0, φ^{π}_{H−1} = 1): đạo hàm = 0, **đứng yên**",
], { fs: 13 }), { x: M, y: 2.7, w: 4.9, h: 2.4 });
block(s, 5.6, 1.05, 3.95, 3.1, "Ví dụ: tăng v_2 (khoảng 2→3)", "", C.accent4);
tb(s, runs("π = (,1; ,2; ,4; ,3), φ = (0; ,1; ,3; ,7; 1), bỏ qua ε:", { fontSize: 12 }), { x: 5.75, y: 1.55, w: 3.65, h: 0.45 });
table(s, [["h", "0", "1", "2", "3", "4"], ["∂φ_h/∂v_2", "0", "−,04", "−,12", "+,12", "0"]], { x: 5.75, y: 2.05, w: 3.65, colW: [1.15, 0.5, 0.5, 0.5, 0.5, 0.5], fs: 11, rowH: 0.3 });
tb(s, runs("Khoảng 2→3 **giãn ra**: bước 1, 2 đi chậm hơn, bước 3 đi xa hơn, hai đầu giữ nguyên.", { fontSize: 12 }), { x: 5.75, y: 2.8, w: 3.65, h: 1.2 });
note(s, "Một logit phân bổ lại tiến độ trên cả chunk, giống tăng xác suất một kết cục thì các kết cục khác giảm theo.", 5.6, 4.3, 3.95, 0.6);

// pptxgenjs writes an <a:pPr> before every run, so a paragraph with several runs gets several pPr
// (invalid OOXML; renderers take the last one, losing the bullet). Keep only the paragraph's first pPr.
async function dropExtraParaProps(file) {
	const fs = require("fs");
	const JSZip = require("jszip");
	const zip = await JSZip.loadAsync(fs.readFileSync(file));
	for (const name of Object.keys(zip.files).filter((n) => /^ppt\/(slides|slideLayouts|slideMasters)\/[^/]+\.xml$/.test(n))) {
		const xml = await zip.file(name).async("string");
		zip.file(name, xml.replace(/(<\/a:r>|<a:br\/>|<\/a:fld>)<a:pPr\b[^>]*>.*?<\/a:pPr>/g, "$1"));
	}
	fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
	await pres.writeFile({ fileName: OUT });
	await dropExtraParaProps(OUT);
	await applyTheme(OUT, THEME);
	console.log("wrote", OUT);
})();
