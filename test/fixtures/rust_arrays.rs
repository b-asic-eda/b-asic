#[unsafe(no_mangle)]
pub extern "C" fn butterfly(src: &[f64; 2], dst: &mut [f64; 2]) {
    dst[0] = src[0] + src[1];
    dst[1] = src[0] - src[1];
}

#[unsafe(no_mangle)]
pub extern "C" fn filter(x: f32, history: &mut [f32; 2]) -> f32 {
    let y = x + 2.0 * history[0] + history[1];
    history[1] = history[0];
    history[0] = x;
    y
}
