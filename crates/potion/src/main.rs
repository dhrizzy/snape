//! potion CLI: see the library docs (src/lib.rs). JSON on stdout; errors {"error": ...} with exit code 1.
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match potion::run(&a, &mut |v| println!("{v}")) {
        Ok(v) => println!("{v}"),
        Err(e) => { println!("{}", serde_json::json!({"error": e})); std::process::exit(1); }
    }
}
