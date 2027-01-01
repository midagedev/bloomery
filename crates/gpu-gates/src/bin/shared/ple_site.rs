//! Where a captured step or verify of the Qwen4 family runs the PLE site's key and value products: ahead of the site's
//! layer, beside the launches of the layer before it, or at the site, in the one chain. The plan runs them ahead where
//! each product reads the table's rows alone, which a BF16 weight's launch does and a Q8_0 one's, over an activation
//! quantized for it, does not.
//!
//! Both facts are read off the template's edges ([`Waits`]), which the capture records from the order the program
//! enqueued its launches in, so no clause here depends on how long a launch ran. The products and the site's gate are
//! the launches that read `ple_key`, `ple_value` and `ple_norm_key`, by the weights' addresses among their parameters.

use bloomery_gpu::arch::qwen3moe::Qwen38Model;
use bloomery_gpu::{NodeInfo, Waits};
use bloomery_gpu_gates::q38_fixture::Shape;
use bloomery_gpu_gates::{GateError, verdict};
use cuda_core::sys;
use gguf::Split;
use gguf::quant::GgmlType;
use model::arch::qwen35moe::names;

/// A file's PLE site, from its header.
#[derive(Clone, Copy, Debug)]
pub struct PleSite {
    layer: usize,
    /// Whether the site's products run ahead of its layer: `ple_key` and `ple_value` are both BF16.
    early: bool,
}

impl PleSite {
    pub fn of(shape: &Shape, file: &Split) -> Result<PleSite, GateError> {
        let layer = shape.ple_layer.ok_or("the header lists no PLE site")?;
        let bf16 = |name: String| {
            let (_, t) = file
                .find(&name)
                .ok_or_else(|| format!("{name}: not in the file"))?;
            Ok::<_, GateError>(t.ty == GgmlType::BF16)
        };
        Ok(PleSite {
            layer,
            early: bf16(names::ple_key(layer))? && bf16(names::ple_value(layer))?,
        })
    }

    /// The captured `nodes` of `m` run the site's products where the header says, each behind the rows' copy, and its
    /// gate behind both: with no path of edges from a product to the gate, the gate may read that product's output
    /// before it is written. A product ahead of its layer stands beside launches of the one before; at the site every
    /// node of the graph is ordered with it.
    pub fn holds(
        self,
        label: &str,
        m: &Qwen38Model,
        (nodes, waits): (&[NodeInfo], &Waits),
    ) -> Result<bool, GateError> {
        let l = self.layer;
        let copies: Vec<usize> = (0..nodes.len())
            .filter(|&i| nodes[i].kind == sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY)
            .collect();
        let &[rows] = &copies[..] else {
            return Err(
                format!("{label}: {} copies, not the PLE rows' alone", copies.len()).into(),
            );
        };
        let reader = |name: String| -> Result<usize, GateError> {
            let at = m.weights().resident("the PLE site", &name)?.at();
            let reads = |i: &usize| {
                nodes[*i]
                    .kernel
                    .as_ref()
                    .is_some_and(|k| k.words.contains(&at))
            };
            let found: Vec<usize> = (0..nodes.len()).filter(reads).collect();
            match found[..] {
                [one] => Ok(one),
                _ => Err(format!("{label}: {} launches read {name}, not one", found.len()).into()),
            }
        };
        let gate = reader(names::ple_norm_key(l))?;
        let mut ok = true;
        for (what, name) in [("key", names::ple_key(l)), ("value", names::ple_value(l))] {
            let product = reader(name)?;
            let beside = waits.beside(product);
            let early = beside > 0;
            let (behind, waited) = (waits.orders(rows, product), waits.orders(product, gate));
            let pass = early == self.early && behind && waited;
            ok &= pass;
            println!(
                "PLE site {label}: the {what} product early={early} (want {}; beside {beside} \
                 nodes), behind the rows' copy {behind}, the gate waits for it {waited} {}",
                self.early,
                verdict(pass)
            );
        }
        Ok(ok)
    }
}
