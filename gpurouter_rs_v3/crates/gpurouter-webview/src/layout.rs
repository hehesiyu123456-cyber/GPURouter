//! Right-edge flush docking geometry and multi-monitor DPI scaling math.
//!
//! Aligned with `sidebar_app.py`:
//! - Expanded panel logical width: 340 px, full monitor work-area height
//! - Collapsed slim LOGO handle logical size: 28 x 120 px, vertically centered

use crate::win32_ffi::RECT;

pub const BASE_DPI: u32 = 96;
pub const SIDEBAR_WIDTH_LOGICAL: i32 = 340;
pub const TAB_WIDTH_LOGICAL: i32 = 28;
pub const TAB_HEIGHT_LOGICAL: i32 = 120;
pub const MIN_PANEL_HEIGHT_PADDING_LOGICAL: i32 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DockState {
    Expanded,
    Collapsed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl WindowRect {
    pub const fn right(&self) -> i32 {
        self.x + self.width
    }

    pub const fn bottom(&self) -> i32 {
        self.y + self.height
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DockGeometry {
    pub work_area: RECT,
    pub dpi: u32,
    pub scale_factor: f64,
    pub expanded: WindowRect,
    pub collapsed: WindowRect,
}

/// Convert logical 96-DPI pixels to physical pixels at `dpi`.
pub fn scale_px(logical: i32, dpi: u32) -> i32 {
    let clamped_dpi = dpi.clamp(72, 480);
    (((logical as f64) * (clamped_dpi as f64)) / (BASE_DPI as f64)).round() as i32
}

/// Clamp `rect` so it stays completely inside `work_area` while keeping width/height positive.
pub fn clamp_to_work_area(rect: WindowRect, work_area: RECT) -> WindowRect {
    let work_w = (work_area.right - work_area.left).max(1);
    let work_h = (work_area.bottom - work_area.top).max(1);
    let width = rect.width.clamp(1, work_w);
    let height = rect.height.clamp(1, work_h);
    let max_x = work_area.right - width;
    let max_y = work_area.bottom - height;
    let x = rect.x.clamp(work_area.left, max_x.max(work_area.left));
    let y = rect.y.clamp(work_area.top, max_y.max(work_area.top));
    WindowRect {
        x,
        y,
        width,
        height,
    }
}

/// Compute right-edge flush expanded + collapsed rectangles for a monitor work area and DPI.
pub fn compute_dock_geometry(work_area: RECT, dpi: u32) -> DockGeometry {
    let clamped_dpi = dpi.clamp(72, 480);
    let scale_factor = (clamped_dpi as f64) / (BASE_DPI as f64);

    let raw_main_w = scale_px(SIDEBAR_WIDTH_LOGICAL, clamped_dpi);
    let raw_tab_w = scale_px(TAB_WIDTH_LOGICAL, clamped_dpi);
    let raw_tab_h = scale_px(TAB_HEIGHT_LOGICAL, clamped_dpi);
    let min_pad = scale_px(MIN_PANEL_HEIGHT_PADDING_LOGICAL, clamped_dpi);

    let work_w = (work_area.right - work_area.left).max(1);
    let work_h = (work_area.bottom - work_area.top).max(raw_tab_h + min_pad);

    let main_w = raw_main_w.min(work_w);
    let main_h = (work_area.bottom - work_area.top).max(1).min(work_h);
    let expanded = clamp_to_work_area(
        WindowRect {
            x: work_area.right - main_w,
            y: work_area.top,
            width: main_w,
            height: main_h,
        },
        work_area,
    );

    let tab_w = raw_tab_w.min(work_w);
    let tab_h = raw_tab_h.min((work_area.bottom - work_area.top).max(1));
    let tab_y = work_area.top + ((work_area.bottom - work_area.top - tab_h).max(0) / 2);
    let collapsed = clamp_to_work_area(
        WindowRect {
            x: work_area.right - tab_w,
            y: tab_y,
            width: tab_w,
            height: tab_h,
        },
        work_area,
    );

    DockGeometry {
        work_area,
        dpi: clamped_dpi,
        scale_factor,
        expanded,
        collapsed,
    }
}

/// Return the rectangle corresponding to `state`.
pub const fn rect_for_state(geo: &DockGeometry, state: DockState) -> WindowRect {
    match state {
        DockState::Expanded => geo.expanded,
        DockState::Collapsed => geo.collapsed,
    }
}

/// Check whether `rect`'s right edge sits flush with `work_area.right` within `tolerance_px`.
pub const fn is_right_edge_flush(rect: WindowRect, work_area: RECT, tolerance_px: i32) -> bool {
    let diff = rect.right() - work_area.right;
    let abs_diff = if diff < 0 { -diff } else { diff };
    abs_diff <= tolerance_px
}

/// Serialize a `DockGeometry` snapshot into compact JSON for the JS bridge.
pub fn geometry_to_json(geo: &DockGeometry, state: DockState, topmost: bool) -> String {
    let collapsed = matches!(state, DockState::Collapsed);
    format!(
        r#"{{"ok":true,"desktop_sidebar":true,"collapsed":{collapsed},"topmost":{topmost},"dpi":{dpi},"scale":{scale:.2},"geometry":{{"screen_left":{sl},"screen_top":{st},"screen_right":{sr},"screen_bottom":{sb},"main_x":{mx},"main_y":{my},"main_w":{mw},"main_h":{mh},"tab_x":{tx},"tab_y":{ty},"tab_w":{tw},"tab_h":{th}}}}}"#,
        collapsed = collapsed,
        topmost = topmost,
        dpi = geo.dpi,
        scale = geo.scale_factor,
        sl = geo.work_area.left,
        st = geo.work_area.top,
        sr = geo.work_area.right,
        sb = geo.work_area.bottom,
        mx = geo.expanded.x,
        my = geo.expanded.y,
        mw = geo.expanded.width,
        mh = geo.expanded.height,
        tx = geo.collapsed.x,
        ty = geo.collapsed.y,
        tw = geo.collapsed.width,
        th = geo.collapsed.height,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docking_100_percent_dpi() {
        let wa = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        let geo = compute_dock_geometry(wa, 96);
        assert_eq!(geo.expanded.width, 340);
        assert_eq!(geo.expanded.height, 1040);
        assert_eq!(geo.expanded.x, 1580);
        assert_eq!(geo.expanded.y, 0);
        assert_eq!(geo.collapsed.width, 28);
        assert_eq!(geo.collapsed.height, 120);
        assert_eq!(geo.collapsed.x, 1892);
        assert_eq!(geo.collapsed.y, 460);
        assert!(is_right_edge_flush(geo.expanded, wa, 0));
        assert!(is_right_edge_flush(geo.collapsed, wa, 0));
    }

    #[test]
    fn docking_multi_dpi_scales_and_right_flush() {
        let wa = RECT {
            left: 1920,
            top: 0,
            right: 4480,
            bottom: 1400,
        };
        for (dpi, exp_w, tab_w, tab_h) in [
            (96, 340, 28, 120),
            (120, 425, 35, 150),
            (144, 510, 42, 180),
            (192, 680, 56, 240),
        ] {
            let geo = compute_dock_geometry(wa, dpi);
            assert_eq!(geo.expanded.width, exp_w, "dpi={dpi}");
            assert_eq!(geo.collapsed.width, tab_w, "dpi={dpi}");
            assert_eq!(geo.collapsed.height, tab_h, "dpi={dpi}");
            assert!(is_right_edge_flush(geo.expanded, wa, 0), "dpi={dpi}");
            assert!(is_right_edge_flush(geo.collapsed, wa, 0), "dpi={dpi}");
            assert!(geo.expanded.x >= wa.left);
            assert!(geo.collapsed.y >= wa.top);
            assert!(geo.collapsed.bottom() <= wa.bottom);
        }
    }

    #[test]
    fn clamp_keeps_window_inside_small_work_area() {
        let wa = RECT {
            left: -1280,
            top: 0,
            right: -1024,
            bottom: 300,
        };
        let clamped = clamp_to_work_area(
            WindowRect {
                x: -5000,
                y: 900,
                width: 400,
                height: 500,
            },
            wa,
        );
        assert_eq!(clamped.x, -1280);
        assert_eq!(clamped.y, 0);
        assert_eq!(clamped.width, 256);
        assert_eq!(clamped.height, 300);
    }
}
