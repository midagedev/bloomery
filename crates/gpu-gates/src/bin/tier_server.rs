//! A tier node (`docs/contrib/dgx-spark.md` 9.5 items 5 and 6): the expert
//! tier of one load, served to node 0 over the control channel
//! (`bloomery_gpu::host::node`). Node 0 names this server's address in
//! `BLOOMERY_TIER_NODES`; each connection gets this process's census, and
//! the first load opened on one is served until node 0 closes it.
//!
//! ```text
//! tier_server --listen <ip:port> [-m <first shard>]
//! ```
//!
//! The model file is `-m`'s, else `$BLOOMERY_REF_MODEL`: this node's own
//! copy, which must hold the rows node 0's plan gives the tier with node 0's
//! headers (checked here, before the card opens) and bytes (each row's sha256,
//! which node 0 compares with its own once the rows are loaded). With neither, the node holds no
//! model file: its census says so, and node 0 streams it its tier's rows from
//! its own file at open, over the tier's link (`bloomery_gpu::host::node::load`;
//! RDMA writes when `BLOOMERY_TIER_LINK=rdma`, the control channel otherwise),
//! each chunk checked against node 0's sha256 as it lands. A fed open prints
//! `fed open: …` once the node is ready for the rows. It serves Qwen3.8's, Kimi K3's and
//! Muse Spark's tier families, and V4.1's, GLM's, Solar-Open2's, Flint's (the exaone-moe files
//! too) and Mistral Large 4's when built with the `deepseek41`, `glm5next`, `solar2`, `flint` or
//! `mistrallarge4` feature; an open of another family is refused by name. The explicit
//! listen address is loopback, private or 198.18.0.0/15 IPv4. Off-host nodes bind their
//! own RDMA or TCP pages over this control channel, which has no authentication and belongs on a trusted
//! network.
//! A port of 0 takes a free
//! one. The server prints `listening on <ip:port>` once bound and
//! `word_ops=<memop|kernel> driver=<cuDriverGetVersion>` once a load's tier
//! opens, serves one load, and exits 0 once node 0 closes that load, whether node 0's side of
//! it came up or failed; a connection that opened no tier (a census, a
//! refused open) leaves it serving the next, and so does an open node 0
//! refuses because a row's bytes are not its own file's: the server prints
//! node 0's reason, which names the row, and gives the tier's card memory
//! back. A lost node 0 ends it with the named loss.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("tier_server", server::run())
}

#[cfg(feature = "gpu")]
mod server {
    use std::io::Write;
    use std::net::{SocketAddr, TcpListener};
    use std::path::PathBuf;

    use bloomery_gpu::arch::qwen3moe::NODE_FAMILY;
    use bloomery_gpu::host::node;
    use bloomery_gpu_gates::{GateError, model_file, ref_model_path};
    use gguf::Split;

    const USAGE: &str = "usage: tier_server --listen <ip:port> [-m <first shard>]";

    pub fn run() -> Result<(), GateError> {
        bloomery_levers::at_main(&[])?;
        let mut listen: Option<SocketAddr> = None;
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            let value = |args: &mut dyn Iterator<Item = String>| {
                args.next()
                    .ok_or_else(|| GateError::from(format!("{a} takes a value: {USAGE}")))
            };
            match a.as_str() {
                "--listen" => {
                    let v = value(&mut args)?;
                    listen = Some(v.parse().map_err(|e| format!("--listen {v:?}: {e}"))?);
                }
                "-m" => model_file::set_model_file(PathBuf::from(value(&mut args)?))?,
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        let listen = listen.ok_or(USAGE)?;
        if !bloomery_levers::tier_ip(listen.ip()) {
            return Err(format!(
                "--listen {listen}: a tier server needs a loopback, private or 198.18.0.0/15 IPv4 address; \
                 the control channel has no authentication"
            )
            .into());
        }
        let file = if model_file::model_file().is_some() || model_file::reference().is_some() {
            let path = ref_model_path()?;
            Some(std::sync::Arc::new(
                Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?,
            ))
        } else {
            None
        };
        let listener = TcpListener::bind(listen).map_err(|e| format!("bind {listen}: {e}"))?;
        let at = listener.local_addr()?;
        println!("listening on {at}");
        std::io::stdout().flush()?;
        node::serve_on(
            &listener,
            file.as_ref(),
            &[
                NODE_FAMILY,
                bloomery_gpu::arch::kimi_k3::NODE_FAMILY,
                bloomery_gpu::arch::musespark::NODE_FAMILY,
                #[cfg(feature = "deepseek41")]
                bloomery_gpu_deepseek41::NODE_FAMILY,
                #[cfg(feature = "glm5next")]
                bloomery_gpu_glm5next::NODE_FAMILY,
                #[cfg(feature = "solar2")]
                bloomery_gpu_solar2::NODE_FAMILY,
                #[cfg(feature = "flint")]
                bloomery_gpu_flint::tier::NODE_FAMILY,
                #[cfg(feature = "mistrallarge4")]
                bloomery_gpu_mistrallarge4::NODE_FAMILY,
            ],
            |words| println!("{words}"),
            |fed| println!("{fed}"),
        )?;
        println!("node 0 closed the load");
        Ok(())
    }
}
