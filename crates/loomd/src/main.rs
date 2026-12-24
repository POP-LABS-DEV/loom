use anyhow::Context;
use clap::Parser;
use loom_core::Config;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(name = "loomd", about = "loom inference router")]
struct Args {
    #[arg(short, long, default_value = "loom.toml")]
    config: PathBuf,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("loomd=info".parse()?))
        .init();

    let args = Args::parse();
    let config =
        Config::load(&args.config).with_context(|| format!("loading {}", args.config.display()))?;
    loomd::serve_from_path(config, Some(args.config)).await
}
