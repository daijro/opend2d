//! linebreak-dump <cases.jsonl>: `IDWriteTextAnalyzer::AnalyzeLineBreakpoints` over each case, one JSON object per
//! line `{"text": "...", "pos": p, "len": l}` or `{"units": [UTF-16 units], ...}` (pos and len default to the whole text), through a source that holds the
//! whole text, so the characters around a sub-range are the source's own. Prints one line per case: the
//! `DWRITE_LINE_BREAKPOINT` bytes, or the failing HRESULT.

#[cfg(not(windows))]
fn main() {
    eprintln!("linebreak-dump requires Windows");
    std::process::exit(2);
}

#[cfg(windows)]
use windows::{core::implement, Win32::Graphics::DirectWrite::*};

#[cfg(windows)]
#[implement(IDWriteTextAnalysisSource)]
struct Source {
    text: Vec<u16>,
}

#[cfg(windows)]
#[allow(non_snake_case)]
impl IDWriteTextAnalysisSource_Impl for Source_Impl {
    fn GetTextAtPosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> windows::core::Result<()> {
        unsafe {
            if (pos as usize) < self.text.len() {
                *s = self.text.as_ptr().add(pos as usize) as *mut u16;
                *len = self.text.len() as u32 - pos;
            } else {
                *s = std::ptr::null_mut();
                *len = 0;
            }
        }
        Ok(())
    }
    fn GetTextBeforePosition(&self, pos: u32, s: *mut *mut u16, len: *mut u32) -> windows::core::Result<()> {
        unsafe {
            if pos > 0 && pos as usize <= self.text.len() {
                *s = self.text.as_ptr() as *mut u16;
                *len = pos;
            } else {
                *s = std::ptr::null_mut();
                *len = 0;
            }
        }
        Ok(())
    }
    fn GetParagraphReadingDirection(&self) -> DWRITE_READING_DIRECTION {
        DWRITE_READING_DIRECTION_LEFT_TO_RIGHT
    }
    fn GetLocaleName(&self, pos: u32, len: *mut u32, name: *mut *mut u16) -> windows::core::Result<()> {
        unsafe {
            *len = (self.text.len() as u32).saturating_sub(pos);
            *name = windows::core::w!("en-us").as_ptr() as *mut u16;
        }
        Ok(())
    }
    fn GetNumberSubstitution(&self, pos: u32, len: *mut u32, ns: *mut Option<IDWriteNumberSubstitution>) -> windows::core::Result<()> {
        unsafe {
            *len = (self.text.len() as u32).saturating_sub(pos);
            *ns = None;
        }
        Ok(())
    }
}

#[cfg(windows)]
#[implement(IDWriteTextAnalysisSink)]
struct Sink {
    out: std::rc::Rc<std::cell::RefCell<Vec<u8>>>,
}

#[cfg(windows)]
#[allow(non_snake_case)]
impl IDWriteTextAnalysisSink_Impl for Sink_Impl {
    fn SetScriptAnalysis(&self, _pos: u32, _len: u32, _sa: *const DWRITE_SCRIPT_ANALYSIS) -> windows::core::Result<()> {
        Ok(())
    }
    fn SetLineBreakpoints(&self, pos: u32, len: u32, bp: *const DWRITE_LINE_BREAKPOINT) -> windows::core::Result<()> {
        let mut out = self.out.borrow_mut();
        let end = (pos + len) as usize;
        if out.len() < end {
            out.resize(end, 0);
        }
        for i in 0..len as usize {
            out[pos as usize + i] = unsafe { (*bp.add(i))._bitfield };
        }
        Ok(())
    }
    fn SetBidiLevel(&self, _pos: u32, _len: u32, _explicit: u8, _resolved: u8) -> windows::core::Result<()> {
        Ok(())
    }
    fn SetNumberSubstitution(&self, _pos: u32, _len: u32, _ns: Option<&IDWriteNumberSubstitution>) -> windows::core::Result<()> {
        Ok(())
    }
}

#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).ok_or_else(|| anyhow::anyhow!("usage: linebreak-dump <cases.jsonl>"))?;
    let analyzer = unsafe { DWriteCreateFactory::<IDWriteFactory>(DWRITE_FACTORY_TYPE_SHARED)?.CreateTextAnalyzer()? };
    for line in std::fs::read_to_string(path)?.lines().filter(|l| !l.trim().is_empty()) {
        let case: serde_json::Value = serde_json::from_str(line)?;
        let text: Vec<u16> = match case["units"].as_array() {
            Some(u) => u.iter().map(|v| v.as_u64().unwrap_or(0) as u16).collect(),
            None => case["text"].as_str().unwrap_or("").encode_utf16().collect(),
        };
        let pos = case["pos"].as_u64().unwrap_or(0) as u32;
        let len = case["len"].as_u64().map_or((text.len() as u32).saturating_sub(pos), |l| l as u32);
        let out = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let src: IDWriteTextAnalysisSource = Source { text }.into();
        let sink: IDWriteTextAnalysisSink = Sink { out: out.clone() }.into();
        match unsafe { analyzer.AnalyzeLineBreakpoints(&src, pos, len, &sink) } {
            Ok(()) => println!("{{\"bp\":{:?}}}", out.borrow()[pos as usize..].to_vec()),
            Err(e) => println!("{{\"hr\":\"0x{:08x}\"}}", e.code().0 as u32),
        }
    }
    Ok(())
}
