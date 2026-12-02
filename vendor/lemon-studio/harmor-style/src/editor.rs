// Copyright (C) 2026 The Honeydew contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//! Harmor Style's editor: a child of the host's window (Win32, X11 on
//! Linux, an NSView on macOS) that paints [`crate::view`] with the os-ui
//! canvas, and the editor logic (platform independent).
//!
//! The pattern is the other Lemon plugins' (`vendor/lemon-studio/citrus`,
//! `lemon-small-fx`): the logic keeps no sound of its own, it edits the
//! eight parameters through [`os_plugkit::vals::Vals`], so an edit shows
//! and sounds at once and the host hears it as automation. Drags are
//! vertical (250 px for a knob's whole range, the fader's travel for a
//! fader), Ctrl drags finer, the wheel moves 1/32 of the range per notch,
//! double-click / Alt-click / middle-click resets to the default, and a
//! right-click opens the parameter menu (Reset, Copy / Paste value, type
//! a value in, create an automation clip when hosted).
//!
//! The partial display and the voice dots are read-only: the bars are
//! [`harmor_style::partial_profile`] for the current formant shift, the
//! dots are the notes the engine is sounding
//! ([`crate::HarmorStyleParams::playing`]).

use std::any::Any;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};

use harmor_style::partial_profile;
use nih_plug::prelude::*;
use os_plugkit::MenuDef;
use os_plugkit::vals::Vals;
use os_ui::kit::menu::{MenuItem, MenuStyle};

use crate::HarmorStyleParams;
use crate::view::{self, Hit, Target, ViewState};

pub struct HarmorStyleEditor {
    pub params: Arc<HarmorStyleParams>,
    /// DPI scale as f32 bits.
    pub scale: AtomicU32,
    /// The open editor window (0 = closed).
    #[cfg_attr(not(windows), allow(dead_code))]
    hwnd: Arc<AtomicIsize>,
    #[cfg(any(target_os = "linux", target_os = "macos", feature = "embed"))]
    slot: os_plugkit::gui::Slot,
}

impl HarmorStyleEditor {
    pub fn new(params: Arc<HarmorStyleParams>) -> Self {
        HarmorStyleEditor {
            params,
            scale: AtomicU32::new(1f32.to_bits()),
            hwnd: Arc::new(AtomicIsize::new(0)),
            #[cfg(any(target_os = "linux", target_os = "macos", feature = "embed"))]
            slot: Default::default(),
        }
    }
}

impl Editor for HarmorStyleEditor {
    fn spawn(
        &self,
        parent: ParentWindowHandle,
        context: Arc<dyn GuiContext>,
    ) -> Box<dyn Any + Send> {
        let scale = f32::from_bits(self.scale.load(Ordering::Relaxed));
        let params = self.params.clone();
        match parent {
            #[cfg(windows)]
            ParentWindowHandle::Win32Hwnd(hwnd) => {
                Box::new(win32::open(hwnd, scale, params, context, self.hwnd.clone()))
            }
            #[cfg(any(target_os = "linux", all(feature = "embed", not(target_os = "macos"))))]
            ParentWindowHandle::X11Window(window) => {
                Box::new(gui::open(window, scale, params, context, &self.slot))
            }
            #[cfg(target_os = "macos")]
            ParentWindowHandle::AppKitNsView(v) => {
                let scale = os_plugkit::gui::backing_scale(v as usize);
                Box::new(gui::open(v as usize, scale, params, context, &self.slot))
            }
            _ => {
                let _ = (context, scale, params);
                Box::new(())
            }
        }
    }

    fn size(&self) -> (u32, u32) {
        (view::W, view::H)
    }

    fn set_scale_factor(&self, factor: f32) -> bool {
        self.scale.store(factor.to_bits(), Ordering::Relaxed);
        true
    }

    // The tick repaints when a parameter moved (see `Logic::poll`).
    fn param_value_changed(&self, _id: &str, _normalized_value: f32) {}
    fn param_modulation_changed(&self, _id: &str, _modulation_offset: f32) {}
    fn param_values_changed(&self) {}
}

/// What the editor window does next.
#[derive(Clone, Debug, PartialEq)]
pub enum Act {
    Repaint,
    Lock,
    Menu(MenuReq, f32, f32),
    TypeIn(String, f32, f32),
    /// Ask the host for an automation clip of parameter `index` (host link).
    Automate(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub enum MenuReq {
    Param(String),
    About,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    None,
    Reset(String),
    CopyValue(String),
    PasteValue(String),
    TypeIn(String),
    Automate(String),
    About,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mods {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Btn {
    Left,
    Right,
    Middle,
}

/// A drag: `v` = the unrounded normalised value it has reached, over
/// `px` for the whole range.
#[derive(Clone, Debug)]
struct Drag {
    id: String,
    v: f32,
    px: f32,
}

pub struct Logic {
    pub vals: Vals,
    pub params: Arc<HarmorStyleParams>,
    pub view: ViewState,
    pub hits: Vec<Hit>,
    drag: Option<Drag>,
    /// Hint text.
    pub hint: String,
    copied: Option<f32>,
    pub hosted: bool,
    /// Completed edits, and how many of them the host was told of
    /// (`take_edit`).
    made: Cell<u64>,
    told: u64,
    /// The last [`Vals::signature`] painted.
    signature: u64,
}

impl Logic {
    pub fn new(params: Arc<HarmorStyleParams>, ctx: Option<Arc<dyn GuiContext>>) -> Self {
        let vals = Vals::new(&*params, params.live.clone(), ctx);
        let signature = vals.signature();
        Logic {
            vals,
            params,
            view: ViewState::default(),
            hits: Vec::new(),
            drag: None,
            hint: String::new(),
            copied: None,
            hosted: false,
            made: Cell::new(0),
            told: 0,
            signature,
        }
    }

    /// One completed edit (a drag let go, a wheel step, a reset, a typed
    /// value): counted for the host (`take_edit`).
    fn edited(&self) {
        self.made.set(self.made.get() + 1);
    }

    /// Whether the host is to be told of edits made since the last call
    /// (host link `Edited`): once a drag is let go, so a drag is one edit.
    pub fn take_edit(&mut self) -> bool {
        if self.made.get() == self.told || self.drag.is_some() {
            return false;
        }
        self.told = self.made.get();
        true
    }

    /// True when a parameter moved since the last paint (an edit from the
    /// host or automation): the window repaints.
    pub fn poll(&mut self) -> bool {
        let s = self.vals.signature();
        if s != self.signature {
            self.signature = s;
            true
        } else {
            false
        }
    }

    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    fn hit(&self, x: f32, y: f32) -> Option<(Target, os_ui::Rect)> {
        self.hits
            .iter()
            .rev()
            .find(|h| h.r.contains(x, y))
            .map(|h| (h.t.clone(), h.r))
    }

    fn hint_for(&self, t: Option<&Target>) -> String {
        match t {
            Some(t) => format!("{}: {}", view::param_name(t.id()), self.vals.text(t.id())),
            None => String::new(),
        }
    }

    fn edit(&mut self, id: &str, norm: f32) {
        self.vals.edit(id, norm);
    }

    fn reset(&mut self, id: &str) {
        let d = self.vals.default_norm(id);
        self.edit(id, d);
        self.edited();
    }

    fn begin_drag(&mut self, id: &str, px: f32, t: Target) -> Vec<Act> {
        self.vals.begin(id);
        self.drag = Some(Drag {
            id: id.into(),
            v: self.vals.norm(id),
            px,
        });
        self.view.pressed = Some(t);
        vec![Act::Repaint, Act::Lock]
    }

    pub fn down(&mut self, x: f32, y: f32, btn: Btn, m: Mods, dbl: bool) -> Vec<Act> {
        self.view.mouse = Some((x, y));
        let Some((t, _)) = self.hit(x, y) else {
            return vec![];
        };
        let id = t.id().to_string();
        let mut acts = vec![Act::Repaint];
        match (&t, btn) {
            (_, Btn::Left) if dbl => self.reset(&id),
            (_, Btn::Left) if m.alt => self.reset(&id),
            (_, Btn::Middle) => self.reset(&id),
            (_, Btn::Right) => acts.push(Act::Menu(MenuReq::Param(id), x, y)),
            (Target::Knob(_), Btn::Left) => acts = self.begin_drag(&id, view::KNOB_PX, t.clone()),
            (Target::Fader(_, px), Btn::Left) => acts = self.begin_drag(&id, *px, t.clone()),
        }
        self.hint = self.hint_for(Some(&t));
        acts
    }

    /// Mouse movement during a locked drag (logical px since the last event).
    pub fn delta(&mut self, _dx: f32, dy: f32, m: Mods) -> Vec<Act> {
        let Some(Drag { id, v, px }) = self.drag.clone() else {
            return vec![];
        };
        let f = if m.ctrl { view::FINE } else { 1.0 };
        let v = (v - dy * f / px).clamp(0.0, 1.0);
        self.vals.set(&id, v);
        self.drag = Some(Drag { id, v, px });
        let t = self.view.pressed.clone();
        self.hint = self.hint_for(t.as_ref());
        vec![Act::Repaint]
    }

    pub fn up(&mut self, _btn: Btn) -> Vec<Act> {
        let Some(d) = self.drag.take() else {
            return vec![];
        };
        self.vals.end(&d.id);
        self.edited();
        self.view.pressed = None;
        vec![Act::Repaint]
    }

    pub fn moved(&mut self, x: f32, y: f32, _m: Mods) -> Vec<Act> {
        self.view.mouse = Some((x, y));
        if self.drag.is_none() {
            let t = self.hit(x, y).map(|h| h.0);
            self.hint = self.hint_for(t.as_ref());
        }
        vec![Act::Repaint]
    }

    pub fn leave(&mut self) -> Vec<Act> {
        self.view.mouse = None;
        self.hint.clear();
        vec![Act::Repaint]
    }

    /// The wheel moves 1/32 of the range per notch (finer with Ctrl).
    pub fn wheel(&mut self, x: f32, y: f32, notches: f32, m: Mods) -> Vec<Act> {
        let Some((t, _)) = self.hit(x, y) else {
            return vec![];
        };
        let id = t.id().to_string();
        let f = if m.ctrl { view::FINE } else { 1.0 };
        let cur = self.vals.norm(&id);
        let next = (cur + notches * view::WHEEL_PART * f).clamp(0.0, 1.0);
        self.edit(&id, next);
        self.edited();
        self.hint = self.hint_for(Some(&t));
        vec![Act::Repaint]
    }

    pub fn menu(&self, req: &MenuReq) -> MenuDef<Cmd> {
        match req {
            MenuReq::Param(id) => {
                let mut m = MenuDef::new(MenuStyle::Context);
                m.head(view::param_name(id), Cmd::None);
                m.add(MenuItem::item("Reset"), Cmd::Reset(id.clone()));
                m.sep(Cmd::None);
                m.add(MenuItem::item("Copy value"), Cmd::CopyValue(id.clone()));
                m.add(
                    MenuItem::item("Paste value").enabled(self.copied.is_some()),
                    Cmd::PasteValue(id.clone()),
                );
                m.add(MenuItem::item("Enter value..."), Cmd::TypeIn(id.clone()));
                // Automation belongs to the host: offered when Lemon Studio hosts the editor (host link).
                m.sep(Cmd::None);
                m.add(
                    MenuItem::item("Create automation clip")
                        .enabled(self.hosted || cfg!(feature = "embed")),
                    Cmd::Automate(id.clone()),
                );
                m.sep(Cmd::None);
                m.add(MenuItem::item("About Harmor Style..."), Cmd::About);
                m
            }
            MenuReq::About => {
                let mut m = MenuDef::new(MenuStyle::Context);
                m.head("Harmor Style", Cmd::None);
                m.add(
                    MenuItem::item(&format!("Version {}", env!("CARGO_PKG_VERSION")))
                        .enabled(false),
                    Cmd::None,
                );
                m.add(
                    MenuItem::item("Honeydew's clean-room additive synthesizer").enabled(false),
                    Cmd::None,
                );
                m
            }
        }
    }

    pub fn pick(&mut self, _req: &MenuReq, cmd: Cmd, x: f32, y: f32) -> Vec<Act> {
        match cmd {
            Cmd::None => {}
            Cmd::Reset(id) => self.reset(&id),
            Cmd::CopyValue(id) => self.copied = Some(self.vals.norm(&id)),
            Cmd::PasteValue(id) => {
                if let Some(v) = self.copied {
                    self.edit(&id, v);
                    self.edited();
                }
            }
            Cmd::TypeIn(id) => return vec![Act::TypeIn(id, x, y)],
            Cmd::Automate(id) => {
                return view::param_index(&id)
                    .map(Act::Automate)
                    .into_iter()
                    .collect();
            }
            Cmd::About => return vec![Act::Menu(MenuReq::About, x, y)],
        }
        vec![Act::Repaint]
    }

    /// The value text a type-in box starts with.
    pub fn value_text(&self, id: &str) -> String {
        self.vals.text(id)
    }

    /// The type-in box that opened on `start` closed with Enter on `text`:
    /// an unchanged box changes nothing.
    pub fn entered(&mut self, id: &str, start: &str, text: &str) {
        if text != start {
            self.typed(id, text);
        }
    }

    /// Applies a typed value with the parameter's own parser.
    pub fn typed(&mut self, id: &str, text: &str) {
        if let Some(n) = self.vals.parse(id, text) {
            self.edit(id, n);
            self.edited();
        }
    }

    /// Paints the editor; `hint` is drawn when the host does not show it.
    pub fn paint(&mut self, c: &mut os_ui::Canvas, palette: &os_theme::Palette) {
        let hint = if self.hosted {
            String::new()
        } else {
            self.hint.clone()
        };
        let profile = partial_profile(self.vals.plain("formant"), 16);
        let playing = [
            self.params.playing[0].load(Ordering::Relaxed),
            self.params.playing[1].load(Ordering::Relaxed),
        ];
        let model = view::Model {
            vals: &self.vals,
            profile,
            playing,
        };
        self.hits = view::paint(c, palette, &model, &self.view, &hint);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The window

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicIsize, Ordering};

    use nih_plug::prelude::GuiContext;
    use os_plugkit::win::{self as pw, CursorLock};
    use os_theme::Palette;
    use os_ui::Canvas;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::InvalidateRect;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::Controls::WM_MOUSELEAVE;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        ReleaseCapture, SetCapture, SetFocus, TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::*;

    use super::{Act, Btn, Logic, Mods};
    use crate::HarmorStyleParams;
    use crate::view;

    const TIMER: usize = 1;

    struct Win {
        hwnd: HWND,
        canvas: Canvas,
        buf: Vec<u32>,
        scale: f32,
        /// Painted size in device px.
        size: (u32, u32),
        logic: Logic,
        palette: Palette,
        last_hint: String,
        lock: CursorLock,
        tracking: bool,
        slot: Arc<AtomicIsize>,
    }

    /// Owns the window; dropping it closes the editor.
    pub struct Handle(isize, Arc<AtomicIsize>);

    // SAFETY: the handle is only an HWND value; the wrapper drops it on the GUI thread.
    unsafe impl Send for Handle {}

    impl Drop for Handle {
        fn drop(&mut self) {
            self.1.store(0, Ordering::Release);
            unsafe { DestroyWindow(self.0 as HWND) };
        }
    }

    fn mods() -> Mods {
        let (ctrl, shift, alt) = pw::mods();
        Mods { ctrl, shift, alt }
    }

    pub fn open(
        parent: *mut c_void,
        scale: f32,
        params: Arc<HarmorStyleParams>,
        ctx: Arc<dyn GuiContext>,
        slot: Arc<AtomicIsize>,
    ) -> Handle {
        let scale = if scale > 0.0 { scale } else { 1.0 };
        let px = |v: u32| (v as f32 * scale).round() as u32;
        let size = (px(view::W), px(view::H));
        unsafe {
            // One window procedure for all the plugins; `register` names the class after it, so each plugin module
            // has its own.
            let class = pw::register("HarmorStyleView", Some(wndproc));
            let win = Box::new(Win {
                hwnd: std::ptr::null_mut(),
                canvas: Canvas::new(size.0, size.1, scale).expect("canvas"),
                buf: vec![0; (size.0 * size.1) as usize],
                scale,
                size,
                logic: Logic::new(params, Some(ctx)),
                palette: os_plugkit::palette(),
                last_hint: String::new(),
                lock: CursorLock::default(),
                tracking: false,
                slot: slot.clone(),
            });
            let title = pw::wide("Harmor Style");
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS,
                0,
                0,
                size.0 as i32,
                size.1 as i32,
                parent as HWND,
                std::ptr::null_mut(),
                GetModuleHandleW(std::ptr::null()),
                Box::into_raw(win) as *const c_void,
            );
            slot.store(hwnd as isize, Ordering::Release);
            // About 33 checks a second (edits the host confirms, the hint).
            SetTimer(hwnd, TIMER, 30, None);
            Handle(hwnd as isize, slot)
        }
    }

    unsafe fn state(hwnd: HWND) -> Option<&'static mut Win> {
        let p = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut Win;
        if p.is_null() {
            None
        } else {
            Some(unsafe { &mut *p })
        }
    }

    unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        unsafe {
            if msg == WM_NCCREATE {
                let cs = lp as *const CREATESTRUCTW;
                let w = (*cs).lpCreateParams as *mut Win;
                (*w).hwnd = hwnd;
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, w as isize);
                return DefWindowProcW(hwnd, msg, wp, lp);
            }
            if msg == WM_NCDESTROY {
                let p = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut Win;
                if !p.is_null() {
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                    (*p).slot.store(0, Ordering::Release);
                    drop(Box::from_raw(p));
                }
                return DefWindowProcW(hwnd, msg, wp, lp);
            }
            let Some(w) = state(hwnd) else {
                return DefWindowProcW(hwnd, msg, wp, lp);
            };
            if msg == os_hostlink::message() {
                return w.host_link(wp, lp);
            }
            match msg {
                WM_PAINT => {
                    w.paint();
                    0
                }
                WM_ERASEBKGND => 1,
                WM_TIMER => {
                    w.poll();
                    0
                }
                WM_LBUTTONDOWN | WM_LBUTTONDBLCLK | WM_RBUTTONDOWN | WM_RBUTTONDBLCLK
                | WM_MBUTTONDOWN => {
                    SetFocus(hwnd);
                    let (x, y) = w.mouse(lp);
                    let btn = match msg {
                        WM_RBUTTONDOWN | WM_RBUTTONDBLCLK => Btn::Right,
                        WM_MBUTTONDOWN => Btn::Middle,
                        _ => Btn::Left,
                    };
                    let acts = w.logic.down(x, y, btn, mods(), msg == WM_LBUTTONDBLCLK);
                    if w.logic.dragging() && !acts.contains(&Act::Lock) {
                        SetCapture(hwnd);
                    }
                    w.run(acts);
                    0
                }
                WM_MOUSEMOVE => {
                    if !w.tracking {
                        let mut tme = TRACKMOUSEEVENT {
                            cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                            dwFlags: TME_LEAVE,
                            hwndTrack: hwnd,
                            dwHoverTime: 0,
                        };
                        TrackMouseEvent(&mut tme);
                        w.tracking = true;
                    }
                    if let Some((dx, dy)) = w.lock.delta() {
                        if dx != 0 || dy != 0 {
                            let acts =
                                w.logic
                                    .delta(dx as f32 / w.scale, dy as f32 / w.scale, mods());
                            w.run(acts);
                        }
                        return 0;
                    }
                    let (x, y) = w.mouse(lp);
                    let acts = w.logic.moved(x, y, mods());
                    w.run(acts);
                    0
                }
                WM_MOUSELEAVE => {
                    w.tracking = false;
                    if !w.lock.locked() && !w.logic.dragging() {
                        let acts = w.logic.leave();
                        w.run(acts);
                    }
                    0
                }
                WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP => {
                    w.lock.unlock();
                    ReleaseCapture();
                    let acts = w.logic.up(Btn::Left);
                    w.run(acts);
                    0
                }
                WM_CAPTURECHANGED => {
                    // Another window took the mouse (not this one capturing again): end the drag.
                    if w.logic.dragging() && lp as HWND != hwnd {
                        w.lock.unlock();
                        let acts = w.logic.up(Btn::Left);
                        w.run(acts);
                    }
                    0
                }
                WM_MOUSEWHEEL => {
                    // Wheel positions are screen coordinates.
                    let mut r: RECT = std::mem::zeroed();
                    GetWindowRect(hwnd, &mut r);
                    let (sx, sy) = pw::xy(lp);
                    let (x, y) = (
                        (sx - r.left) as f32 / w.scale,
                        (sy - r.top) as f32 / w.scale,
                    );
                    let notches = ((wp >> 16) & 0xffff) as u16 as i16 as f32 / 120.0;
                    let acts = w.logic.wheel(x, y, notches, mods());
                    w.run(acts);
                    0
                }
                WM_DESTROY => {
                    KillTimer(hwnd, TIMER);
                    w.lock.unlock();
                    0
                }
                _ => DefWindowProcW(hwnd, msg, wp, lp),
            }
        }
    }

    impl Win {
        fn mouse(&self, l: LPARAM) -> (f32, f32) {
            let (x, y) = pw::xy(l);
            (x as f32 / self.scale, y as f32 / self.scale)
        }

        fn screen(&self, x: f32, y: f32) -> (i32, i32) {
            pw::to_screen(self.hwnd, (x * self.scale) as i32, (y * self.scale) as i32)
        }

        fn invalidate(&self) {
            unsafe { InvalidateRect(self.hwnd, std::ptr::null(), 0) };
        }

        /// Timer: a parameter moved, the hint for the host.
        fn poll(&mut self) {
            if self.logic.poll() {
                self.invalidate();
            }
            if self.logic.hint != self.last_hint {
                self.last_hint = self.logic.hint.clone();
                if self.logic.hosted {
                    os_hostlink::to_host(self.hwnd as isize, os_hostlink::Cmd::Changed, 0);
                }
            }
            if self.logic.take_edit() && self.logic.hosted {
                os_hostlink::to_host(self.hwnd as isize, os_hostlink::Cmd::Edited, 0);
            }
        }

        fn run(&mut self, acts: Vec<Act>) {
            let mut repaint = false;
            for a in acts {
                match a {
                    Act::Repaint => repaint = true,
                    Act::Lock => self.lock.lock(self.hwnd),
                    Act::Menu(req, x, y) => {
                        let def = self.logic.menu(&req);
                        let (sx, sy) = self.screen(x, y);
                        if let Some(cmd) =
                            pw::popup(self.hwnd, sx, sy, &def, &self.palette, self.scale)
                        {
                            let acts = self.logic.pick(&req, cmd, x, y);
                            self.run(acts);
                        }
                        repaint = true;
                    }
                    Act::TypeIn(id, x, y) => {
                        let (sx, sy) = self.screen(x, y);
                        let cur = self.logic.value_text(&id);
                        if let Some(t) = pw::type_in(self.hwnd, sx, sy, &cur, self.scale) {
                            self.logic.entered(&id, &cur, &t);
                        }
                        repaint = true;
                    }
                    Act::Automate(i) => {
                        os_hostlink::to_host(
                            self.hwnd as isize,
                            os_hostlink::Cmd::Automate,
                            i as isize,
                        );
                    }
                }
            }
            if repaint {
                self.invalidate();
            }
        }

        /// Answers the host (spec `plugins/host-link.md`): one page, the hint line. Unknown commands return 0.
        unsafe fn host_link(&mut self, wp: WPARAM, lp: LPARAM) -> LRESULT {
            use os_hostlink::{Cmd, PageIcon};
            let Some(cmd) = Cmd::from_usize(wp) else {
                return 0;
            };
            match cmd {
                Cmd::Hello => {
                    self.logic.hosted = true;
                    self.invalidate();
                    os_hostlink::VERSION as LRESULT
                }
                Cmd::PageCount => 1,
                Cmd::PageIcon => PageIcon::Plugin as LRESULT,
                Cmd::GetPage | Cmd::SetPage => 0,
                Cmd::Metrics => os_hostlink::pack_size(view::W, view::H),
                Cmd::Hint => {
                    if lp != 0 {
                        // SAFETY: the host passes a `HintBuf` of its own process (spec: host-link.md).
                        unsafe { &mut *(lp as *mut os_hostlink::HintBuf) }.set(&self.logic.hint);
                    }
                    1
                }
                Cmd::Changed
                | Cmd::Note
                | Cmd::Automate
                | Cmd::Audio
                | Cmd::Resizable
                | Cmd::SetSize
                | Cmd::Notes
                | Cmd::Edited => 0,
            }
        }

        fn paint(&mut self) {
            let (hdc, ps) = pw::begin_paint(self.hwnd);
            self.logic.paint(&mut self.canvas, &self.palette);
            self.buf.resize((self.size.0 * self.size.1) as usize, 0);
            self.canvas.copy_to_xrgb(&mut self.buf);
            pw::blit(hdc, &self.buf, self.size.0, self.size.1);
            pw::end_paint(self.hwnd, &ps);
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos", feature = "embed"))]
mod gui {
    use std::sync::Arc;

    use nih_plug::prelude::GuiContext;
    use os_hostlink::{Cmd, PageIcon, Peer};
    use os_plugkit::gui::{self as px, Button, Input, Window};
    use os_theme::Palette;
    use os_ui::Canvas;

    use super::{Act, Btn, Logic, Mods};
    use crate::HarmorStyleParams;

    /// The editor on its GUI thread.
    struct Ed {
        win: Window,
        canvas: Canvas,
        buf: Vec<u32>,
        scale: f32,
        size: (u32, u32),
        logic: Logic,
        palette: Palette,
        last_hint: String,
        dirty: bool,
        /// The host link: the host finds the editor by the window it gave it (spec: plugins/host-link.md).
        link: Arc<Peer>,
    }

    impl Drop for Ed {
        /// The editor closes: the host no longer finds it.
        fn drop(&mut self) {
            self.link.unregister();
        }
    }

    /// Owns the editor thread; dropping it closes the editor.
    pub struct Handle(#[allow(dead_code)] Option<px::EditorThread>);

    pub fn open(
        parent: px::Parent,
        scale: f32,
        params: Arc<HarmorStyleParams>,
        ctx: Arc<dyn GuiContext>,
        slot: &px::Slot,
    ) -> Handle {
        let scale = if scale > 0.0 { scale } else { 1.0 };
        let size = (
            (crate::view::W as f32 * scale).round() as u32,
            (crate::view::H as f32 * scale).round() as u32,
        );
        let wake = slot.clone();
        let link = Peer::register(
            parent as u64,
            vec![PageIcon::Plugin],
            (crate::view::W, crate::view::H),
            move || px::notify(&wake),
        );
        let peer = link.clone();
        let thread = px::spawn(parent, size, slot, move |win| {
            let Ok(canvas) = Canvas::new(size.0, size.1, scale) else {
                return;
            };
            let logic = Logic::new(params, Some(ctx));
            let ed = Ed {
                win,
                canvas,
                buf: Vec::new(),
                scale,
                size,
                logic,
                palette: os_plugkit::palette(),
                last_hint: String::new(),
                dirty: true,
                link: peer,
            };
            ed.run();
        });
        if thread.is_none() {
            link.unregister();
        }
        Handle(thread)
    }

    fn btn(b: Button) -> Btn {
        match b {
            Button::Left => Btn::Left,
            Button::Right => Btn::Right,
            Button::Middle => Btn::Middle,
        }
    }

    impl Ed {
        fn run(mut self) {
            while let Some(input) = self.win.next() {
                match input {
                    Input::Expose => self.dirty = true,
                    Input::Tick => self.poll(),
                    Input::Down { x, y, btn: b, dbl } => {
                        let (x, y) = (x / self.scale, y / self.scale);
                        let acts =
                            self.logic
                                .down(x, y, btn(b), self.mods(), dbl && b == Button::Left);
                        self.act(acts);
                    }
                    Input::Move { x, y } => {
                        let acts = self
                            .logic
                            .moved(x / self.scale, y / self.scale, self.mods());
                        self.act(acts);
                    }
                    Input::Delta { dx, dy } => {
                        let acts = self
                            .logic
                            .delta(dx / self.scale, dy / self.scale, self.mods());
                        self.act(acts);
                    }
                    Input::Up { .. } => {
                        self.win.unlock();
                        let acts = self.logic.up(Btn::Left);
                        self.act(acts);
                    }
                    Input::Leave => {
                        if !self.win.locked() && !self.logic.dragging() {
                            let acts = self.logic.leave();
                            self.act(acts);
                        }
                    }
                    Input::Wheel { x, y, notches } => {
                        let acts =
                            self.logic
                                .wheel(x / self.scale, y / self.scale, notches, self.mods());
                        self.act(acts);
                    }
                    Input::Key { .. } | Input::Drop { .. } => {}
                }
                if self.dirty && self.win.idle() {
                    self.paint();
                }
            }
            os_plugkit::park!(self);
        }

        fn mods(&self) -> Mods {
            let (ctrl, shift, alt) = self.win.mods();
            Mods { ctrl, shift, alt }
        }

        fn screen(&self, x: f32, y: f32) -> (i32, i32) {
            self.win
                .to_root((x * self.scale) as i32, (y * self.scale) as i32)
        }

        /// Timer / parameter change: expire confirmed overlay values and repaint.
        fn poll(&mut self) {
            self.logic.vals.expire();
            if self.logic.poll() {
                self.dirty = true;
            }
            if self.logic.hint != self.last_hint {
                self.last_hint.clone_from(&self.logic.hint);
                self.link.set_hint(&self.logic.hint);
                self.link.to_host(Cmd::Changed, 0);
                self.dirty = true;
            }
            if self.logic.take_edit() {
                self.link.to_host(Cmd::Edited, 0);
            }
            self.logic.hosted = self.link.hosted();
        }

        fn act(&mut self, acts: Vec<Act>) {
            for a in acts {
                match a {
                    Act::Repaint => self.dirty = true,
                    Act::Lock => self.win.lock(),
                    Act::Menu(req, x, y) => {
                        let def = self.logic.menu(&req);
                        let (sx, sy) = self.screen(x, y);
                        if let Some(cmd) = self.win.popup(sx, sy, &def, &self.palette, self.scale) {
                            let acts = self.logic.pick(&req, cmd, x, y);
                            self.act(acts);
                        }
                        self.dirty = true;
                    }
                    Act::TypeIn(id, x, y) => {
                        let (sx, sy) = self.screen(x, y);
                        let cur = self.logic.value_text(&id);
                        if let Some(t) = self.win.type_in(sx, sy, &cur, self.scale) {
                            self.logic.entered(&id, &cur, &t);
                        }
                        self.dirty = true;
                    }
                    Act::Automate(i) => {
                        self.link.to_host(Cmd::Automate, i as isize);
                    }
                }
            }
        }

        fn paint(&mut self) {
            self.dirty = false;
            self.logic.paint(&mut self.canvas, &self.palette);
            self.buf.resize((self.size.0 * self.size.1) as usize, 0);
            self.canvas.copy_to_xrgb(&mut self.buf);
            self.win.blit(&self.buf, self.size.0, self.size.1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logic() -> Logic {
        let mut l = Logic::new(Arc::new(HarmorStyleParams::default()), None);
        paint(&mut l);
        l
    }

    fn paint(l: &mut Logic) {
        let mut c = os_ui::Canvas::new(view::W, view::H, 1.0).unwrap();
        l.paint(&mut c, &os_plugkit::palette());
    }

    fn centre(l: &Logic, t: &Target) -> (f32, f32) {
        let h = l
            .hits
            .iter()
            .rev()
            .find(|h| &h.t == t)
            .unwrap_or_else(|| panic!("no hit {t:?}"));
        (h.r.cx(), h.r.cy())
    }

    /// The controls sit where the view draws them, and every parameter has one.
    #[test]
    fn controls_sit_where_the_view_draws_them() {
        let l = logic();
        for (t, x, y) in [
            (Target::Knob("pitch"), 68.0, 206.0),
            (Target::Knob("formant"), 164.0, 206.0),
            (Target::Knob("cutoff"), 484.0, 206.0),
            (Target::Fader("attack", 98.0), 258.0, 213.0),
            (Target::Fader("decay", 98.0), 306.0, 213.0),
            (Target::Fader("sustain", 98.0), 354.0, 213.0),
            (Target::Fader("release", 98.0), 402.0, 213.0),
            (Target::Fader("volume", 98.0), 576.0, 213.0),
        ] {
            let h = l
                .hits
                .iter()
                .find(|h| h.t == t)
                .unwrap_or_else(|| panic!("{t:?}"));
            assert!(h.r.contains(x, y), "{t:?} at {:?}", h.r);
        }
        assert_eq!(l.hits.len(), 8, "one hit per parameter");
    }

    /// Dragging a knob up moves its value up, and letting go ends the gesture.
    #[test]
    fn a_knob_drag_moves_its_value() {
        let mut l = logic();
        let (x, y) = centre(&l, &Target::Knob("pitch"));
        assert_eq!(l.vals.plain("pitch"), 0.0);
        let acts = l.down(x, y, Btn::Left, Mods::default(), false);
        assert!(acts.contains(&Act::Lock));
        assert!(l.dragging());
        // 62.5 px of the knob's 250 px range is a quarter of the range:
        // pitch 0 -> +12 st.
        l.delta(0.0, -62.5, Mods::default());
        assert!(
            (l.vals.plain("pitch") - 12.0).abs() < 0.01,
            "{}",
            l.vals.plain("pitch")
        );
        let acts = l.up(Btn::Left);
        assert!(acts.contains(&Act::Repaint));
        assert!(!l.dragging());
        assert!(l.take_edit(), "a finished drag is one edit for the host");
        assert!(!l.take_edit());
    }

    /// Double-click resets a knob to its default.
    #[test]
    fn double_click_resets_to_the_default() {
        let mut l = logic();
        l.vals.edit("pitch", 1.0);
        assert_eq!(l.vals.plain("pitch"), 24.0);
        let (x, y) = centre(&l, &Target::Knob("pitch"));
        l.down(x, y, Btn::Left, Mods::default(), true);
        assert!((l.vals.plain("pitch") - 0.0).abs() < 0.01);
    }

    /// The wheel steps a fader, and the menu's Reset works too.
    #[test]
    fn wheel_and_menu_reset_move_a_fader() {
        let mut l = logic();
        let (x, y) = centre(&l, &Target::Fader("volume", 98.0));
        assert!((l.vals.plain("volume") - 0.8).abs() < 0.01);
        l.wheel(x, y, -4.0, Mods::default());
        let after_wheel = l.vals.plain("volume");
        assert!(after_wheel < 0.8, "{after_wheel}");
        l.pick(
            &MenuReq::Param("volume".to_string()),
            Cmd::Reset("volume".to_string()),
            x,
            y,
        );
        assert!((l.vals.plain("volume") - 0.8).abs() < 0.01);
    }

    /// Typing a value in applies it through the parameter's own parser.
    #[test]
    fn typing_a_value_applies_it() {
        let mut l = logic();
        l.typed("cutoff", "1000");
        assert!(
            (l.vals.plain("cutoff") - 1000.0).abs() < 1.0,
            "{}",
            l.vals.plain("cutoff")
        );
        l.typed("cutoff", "not a number");
        assert!(
            (l.vals.plain("cutoff") - 1000.0).abs() < 1.0,
            "a bad value changes nothing"
        );
    }

    /// The editor is the fixed size the rack card shows.
    #[test]
    fn editor_size_is_fixed() {
        let e = HarmorStyleEditor::new(Arc::new(HarmorStyleParams::default()));
        assert_eq!(e.size(), (view::W, view::H));
        assert_eq!((view::W, view::H), (640, 360));
    }
}
