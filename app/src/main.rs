// Potionmaster desktop app: plan and compile models for Snape. The heavy lifting runs in the Python compiler
// (compiler/pm_cli.py, one JSON object per call) on a background thread; this UI repaints only while it animates.
#![windows_subsystem = "windows"]

use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, RichText, Sense, Stroke, Vec2};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{channel, Receiver};

const ACCENT: Color32 = Color32::from_rgb(140, 116, 255);
const ACCENT2: Color32 = Color32::from_rgb(64, 200, 170);
const BG: Color32 = Color32::from_rgb(16, 18, 24);
const PANEL: Color32 = Color32::from_rgb(24, 27, 35);
const CARD: Color32 = Color32::from_rgb(31, 35, 45);
const MUTED: Color32 = Color32::from_rgb(150, 158, 175);
const ERR: Color32 = Color32::from_rgb(255, 120, 110);
const PRESETS: [&str; 6] = ["Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolLM2-135M", "unsloth/gemma-3-1b-it",
    "ibm-granite/granite-3.1-1b-a400m-instruct", "ibm-granite/granite-4.0-h-1b", "Qwen/Qwen3-30B-A3B"];

#[derive(PartialEq, Clone, Copy)]
enum Kind { Plan, Compile, Images }

struct App {
    model: String,
    fmt: &'static str,
    ctx_len: u32,
    kv8: bool,
    python: String,
    root: Option<PathBuf>,
    job: Option<(Kind, Receiver<Result<Value, String>>, f64)>,
    plan: Option<Value>,
    plan_at: f64,
    images: Vec<Value>,
    toast: Option<(String, bool, f64)>,
}

fn find_root() -> Option<PathBuf> {
    let ok = |p: &Path| p.join("compiler").join("pm_cli.py").is_file();
    if let Ok(r) = std::env::var("SNAPE_ROOT") {
        let p = PathBuf::from(r);
        if ok(&p) { return Some(p); }
    }
    let starts = [std::env::current_exe().ok(), std::env::current_dir().ok()];
    starts.into_iter().flatten().find_map(|s| s.ancestors().find(|p| ok(p)).map(Path::to_path_buf))
}

fn run_cli(python: &str, root: &Path, args: &[String]) -> Result<Value, String> {
    let mut cmd = Command::new(python);
    cmd.arg(root.join("compiler").join("pm_cli.py")).args(args).current_dir(root);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up
    }
    let out = cmd.output().map_err(|e| format!("could not start {python}: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let last = text.lines().rev().find(|l| l.trim_start().starts_with('{') || l.trim_start().starts_with('['));
    let v: Value = match last {
        Some(l) => serde_json::from_str(l).map_err(|e| format!("bad JSON from compiler: {e}"))?,
        None => return Err(format!("compiler gave no result. {}", String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or(""))),
    };
    match v.get("error").and_then(Value::as_str) {
        Some(e) => Err(e.to_string()),
        None => Ok(v),
    }
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        style(&cc.egui_ctx);
        let python = std::env::var("SNAPE_PYTHON").unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() });
        let mut app = App { model: PRESETS[0].into(), fmt: "w4", ctx_len: 2048, kv8: false, python, root: find_root(), job: None,
            plan: None, plan_at: 0.0, images: vec![], toast: None };
        app.start(Kind::Images, &cc.egui_ctx);
        app
    }

    fn start(&mut self, kind: Kind, ctx: &egui::Context) {
        let Some(root) = self.root.clone() else {
            self.toast = Some(("Snape repo not found: set SNAPE_ROOT or run from inside the repo".into(), true, ctx.input(|i| i.time)));
            return;
        };
        let mut args: Vec<String> = vec![match kind { Kind::Plan => "plan", Kind::Compile => "compile", Kind::Images => "images" }.into()];
        if kind != Kind::Images {
            args.extend([self.model.trim().to_string(), "--fmt".into(), self.fmt.into(), "--ctx".into(), self.ctx_len.to_string()]);
            if self.kv8 { args.push("--kv8".into()); }
        }
        let (tx, rx) = channel();
        let (python, c) = (self.python.clone(), ctx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(run_cli(&python, &root, &args));
            c.request_repaint();
        });
        self.job = Some((kind, rx, ctx.input(|i| i.time)));
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let now = ctx.input(|i| i.time);
        let Some((kind, rx, t0)) = &self.job else { return };
        let (kind, t0) = (*kind, *t0);
        let Ok(res) = rx.try_recv() else { return };
        self.job = None;
        match (kind, res) {
            (Kind::Plan, Ok(v)) => {
                self.toast = Some((format!("Planned in {:.1}s", now - t0), false, now));
                self.plan = Some(v);
                self.plan_at = now;
            }
            (Kind::Compile, Ok(v)) => {
                self.toast = Some((format!("Compiled {} ({} MB) in {}s", s(&v, "file"), num(&v, "mb"), num(&v, "secs")), false, now));
                self.start(Kind::Images, ctx);
            }
            (Kind::Images, Ok(v)) => self.images = v.as_array().cloned().unwrap_or_default(),
            (_, Err(e)) => self.toast = Some((e, true, now)),
        }
    }
}

fn s(v: &Value, k: &str) -> String { v.get(k).and_then(Value::as_str).unwrap_or("").to_string() }
fn num(v: &Value, k: &str) -> f64 { v.get(k).and_then(Value::as_f64).unwrap_or(0.0) }
fn ease(t: f64) -> f32 { let t = t.clamp(0.0, 1.0) as f32; 1.0 - (1.0 - t).powi(3) }   // ease-out cubic

fn style(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.extreme_bg_color = Color32::from_rgb(12, 14, 19);
    v.selection.bg_fill = ACCENT;
    v.hyperlink_color = ACCENT;
    for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = CornerRadius::same(8);
    }
    v.widgets.inactive.weak_bg_fill = CARD;
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(44, 49, 63);
    v.widgets.active.weak_bg_fill = ACCENT;
    ctx.set_visuals(v);
    ctx.style_mut(|st| {
        st.spacing.item_spacing = Vec2::new(8.0, 8.0);
        st.spacing.button_padding = Vec2::new(12.0, 7.0);
        st.animation_time = 0.18;
    });
}

fn card(ui: &mut egui::Ui, alpha: f32, add: impl FnOnce(&mut egui::Ui)) {
    Frame::new().fill(CARD.gamma_multiply(alpha)).corner_radius(CornerRadius::same(12)).inner_margin(Margin::same(14))
        .stroke(Stroke::new(1.0, Color32::from_white_alpha((10.0 * alpha) as u8))).show(ui, add);
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll(ctx);
        let now = ctx.input(|i| i.time);
        let busy = self.job.is_some();

        egui::TopBottomPanel::top("top").frame(Frame::new().fill(PANEL).inner_margin(Margin::symmetric(18, 12))).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Potionmaster").size(22.0).strong().color(Color32::WHITE));
                ui.label(RichText::new("Snape compiler").size(14.0).color(MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some((kind, _, t0)) = &self.job {
                        ui.label(RichText::new(format!("{} {:.0}s", match kind { Kind::Plan => "Planning", Kind::Compile => "Compiling", Kind::Images => "Loading" }, now - t0)).color(MUTED));
                        ui.add(egui::Spinner::new().size(16.0).color(ACCENT));
                    }
                });
            });
        });

        egui::SidePanel::left("controls").exact_width(310.0).resizable(false)
            .frame(Frame::new().fill(PANEL).inner_margin(Margin::same(18))).show(ctx, |ui| {
            ui.label(RichText::new("MODEL").size(11.0).color(MUTED));
            ui.add(egui::TextEdit::singleline(&mut self.model).desired_width(f32::INFINITY).hint_text("HF id or config.json"));
            ui.horizontal_wrapped(|ui| {
                for p in PRESETS {
                    let short = p.rsplit('/').next().unwrap_or(p);
                    if ui.selectable_label(self.model == p, RichText::new(short).size(12.0)).clicked() { self.model = p.into(); }
                }
            });
            ui.add_space(10.0);
            ui.label(RichText::new("WEIGHTS").size(11.0).color(MUTED));
            ui.horizontal(|ui| {
                for (f, label) in [("w4", "4-bit"), ("w8", "8-bit"), ("w16", "BF16")] {
                    ui.selectable_value(&mut self.fmt, f, label);
                }
            });
            ui.add_space(10.0);
            ui.label(RichText::new("CONTEXT").size(11.0).color(MUTED));
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.ctx_len).range(16..=1_048_576).speed(64));
                for (n, l) in [(2048, "2K"), (8192, "8K"), (32768, "32K"), (131072, "128K")] {
                    if ui.selectable_label(self.ctx_len == n, l).clicked() { self.ctx_len = n; }
                }
            });
            ui.add_space(10.0);
            ui.label(RichText::new("KV CACHE").size(11.0).color(MUTED));
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.kv8, false, "BF16");
                ui.selectable_value(&mut self.kv8, true, "8-bit");
            });
            ui.add_space(18.0);
            let wide = Vec2::new(ui.available_width(), 38.0);
            let plan_btn = egui::Button::new(RichText::new("Plan").strong().color(Color32::WHITE)).fill(ACCENT).min_size(wide);
            if ui.add_enabled(!busy, plan_btn).on_hover_text("Fast: shapes only, nothing downloaded").clicked() { self.start(Kind::Plan, ctx); }
            let comp_btn = egui::Button::new(RichText::new("Compile image").strong()).stroke(Stroke::new(1.0, ACCENT)).min_size(wide);
            if ui.add_enabled(!busy, comp_btn).on_hover_text("Downloads real weights and writes a .snp image for Spinner").clicked() {
                self.start(Kind::Compile, ctx);
            }
            ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                ui.add(egui::TextEdit::singleline(&mut self.python).desired_width(f32::INFINITY));
                ui.label(RichText::new("PYTHON (with the compiler's packages)").size(11.0).color(MUTED));
                if let Some((msg, err, t)) = &self.toast {
                    let a = 1.0 - ease((now - t - 6.0) / 0.6);   // stays 6 s, then fades
                    if a > 0.0 {
                        let c = if *err { ERR } else { ACCENT2 };
                        Frame::new().fill(c.gamma_multiply(0.15 * a)).corner_radius(CornerRadius::same(8)).inner_margin(Margin::same(10))
                            .show(ui, |ui| { ui.label(RichText::new(msg).color(c.gamma_multiply(a))); });
                        ctx.request_repaint();
                    }
                }
            });
        });

        egui::CentralPanel::default().frame(Frame::new().fill(BG).inner_margin(Margin::same(20))).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let t = now - self.plan_at;
                let k = ease(t / 0.7);
                if k < 1.0 { ctx.request_repaint(); }
                match &self.plan {
                    None => {
                        ui.add_space(60.0);
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new("Pick a model and press Plan").size(20.0).color(Color32::WHITE));
                            ui.label(RichText::new("See weight size, instructions per token and modelled tok/s on the ZCU102 and the Snape chip.").color(MUTED));
                        });
                    }
                    Some(p) => plan_view(ui, p, k),
                }
                ui.add_space(14.0);
                card(ui, 1.0, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Compiled images").size(16.0).strong().color(Color32::WHITE));
                        ui.label(RichText::new("build/images, run with spinner/spinner.py").color(MUTED));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.add_enabled(!busy, egui::Button::new("Refresh")).clicked() { self.start(Kind::Images, ctx); }
                        });
                    });
                    if self.images.is_empty() { ui.label(RichText::new("None yet.").color(MUTED)); }
                    for im in &self.images {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(s(im, "file")).monospace());
                            ui.label(RichText::new(format!("{} MB", num(im, "mb"))).color(MUTED));
                            ui.label(RichText::new(s(im, "when")).color(MUTED));
                        });
                    }
                });
            });
        });
        if busy { ctx.request_repaint_after(std::time::Duration::from_millis(33)); }
    }
}

fn plan_view(ui: &mut egui::Ui, p: &Value, k: f32) {
    let mut sub = format!("{}  ·  {} layers  ·  hidden {}", s(p, "family"), num(p, "layers"), num(p, "hidden"));
    if num(p, "experts") > 0.0 { sub += &format!("  ·  {} experts", num(p, "experts")); }
    ui.label(RichText::new(s(p, "model")).size(20.0).strong().color(Color32::WHITE));
    ui.label(RichText::new(sub).color(MUTED));
    ui.add_space(10.0);
    let perf = p.get("perf").and_then(Value::as_array).cloned().unwrap_or_default();
    let best = perf.iter().map(|r| num(r, "tok_s")).fold(0.0, f64::max);
    let mut kpis = vec![
        (format!("{:.2} GB", num(p, "weight_gb") * k as f64), format!("weights ({})", s(p, "fmt").to_uppercase())),
        (format!("{:.0}", num(p, "instr") * k as f64), "instructions / token".to_string()),
        (format!("{:.0}", best * k as f64), "best modelled tok/s".to_string()),
    ];
    if let Some(kv) = p.get("kv_mb").and_then(Value::as_f64) {
        kpis.insert(2, (format!("{:.0} MB", kv * k as f64), format!("KV + state @ {}", num(p, "ctx"))));
    }
    ui.columns(kpis.len(), |cols| {
        for (c, (v, l)) in cols.iter_mut().zip(kpis) {
            card(c, k, |ui| {
                ui.label(RichText::new(v).size(24.0).strong().color(Color32::WHITE));
                ui.label(RichText::new(l).size(12.0).color(MUTED));
            });
        }
    });
    ui.add_space(12.0);
    card(ui, k, |ui| {
        ui.label(RichText::new("Modelled speed").size(16.0).strong().color(Color32::WHITE));
        ui.label(RichText::new("snape-perf cycle model, not hardware measurements").size(12.0).color(MUTED));
        ui.add_space(6.0);
        let max_log = best.max(1.0).log10() as f32 + 0.3;
        for (i, r) in perf.iter().enumerate() {
            let hw = s(r, "hw");
            let name = hw.split(" (").next().unwrap_or(&hw).to_string();
            let kk = ease((k as f64 * 1.2 - i as f64 * 0.06).max(0.0));   // bars arrive one after another
            ui.horizontal(|ui| {
                ui.add_sized([150.0, 20.0], egui::Label::new(RichText::new(format!("{name} @ pos {}", num(r, "pos"))).size(12.0).color(MUTED)).truncate());
                let w = (ui.available_width() - 110.0).max(40.0);
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 18.0), Sense::hover());
                let frac = ((num(r, "tok_s").max(1.0).log10() as f32 + 0.3) / max_log).clamp(0.02, 1.0) * kk;
                let painter = ui.painter();
                painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(40, 44, 56));
                let mut bar = rect;
                bar.set_width(rect.width() * frac);
                painter.rect_filled(bar, CornerRadius::same(6), if name.contains("chip") { ACCENT } else { ACCENT2 });
                ui.label(RichText::new(format!("{:.0} tok/s", num(r, "tok_s") * kk as f64)).strong().color(Color32::WHITE));
                if let Some(b) = r.get("busy").and_then(Value::as_object) {
                    resp.on_hover_text(b.iter().map(|(k, v)| format!("{k}: {}%", v)).collect::<Vec<_>>().join("\n"));
                }
            });
        }
        ui.label(RichText::new("Bars use a log scale. Hover a bar for where the cycles go.").size(12.0).color(MUTED));
    });
}

fn main() -> eframe::Result {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_title("Potionmaster").with_inner_size([1120.0, 740.0]).with_min_inner_size([820.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native("Potionmaster", opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
