//! spin CLI: JSON commands on stdin, one per line; JSON events on stdout (the same protocol as spinner/sp_cli.py).
use std::io::BufRead;
fn main() {
    let dir = std::env::var_os("SNAPE_IMAGES").map(std::path::PathBuf::from).unwrap_or_else(|| "images".into());
    let mut eng = spin::Engine { session: None, images_dir: dir };
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        match serde_json::from_str(&line) {
            Ok(c) => eng.handle(&c, &mut |v| println!("{v}")),
            Err(e) => println!("{}", serde_json::json!({"error": format!("bad json: {e}")})),
        }
    }
}
