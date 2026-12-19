use anyhow::{Result, ensure};

pub fn run(args: &[String]) -> Result<()> {
    ensure!(args.len() <= 1, "usage: ae-tool check-snapshot [GAME|FILE.wasm]");
    let game = args.first().map_or("skirmish", String::as_str);
    ae_wasm::snapshot::check(&ae_sim::build::game(game)?)?;
    println!("check-snapshot passed for {game}");
    Ok(())
}
