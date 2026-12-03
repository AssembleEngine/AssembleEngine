//! Print a game's components with their view classes and fields.
fn main() -> anyhow::Result<()> {
    let name = std::env::args().nth(1).unwrap_or_else(|| "skirmish".into());
    let wasm = ae_sim::build::game(&name)?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    for c in &schema.components {
        let fields: Vec<&str> = c.fields.iter().map(|f| f.name.as_str()).collect();
        println!("{:#018x} {} view {} [{}]", c.id, c.name, c.view, fields.join(", "));
    }
    Ok(())
}
