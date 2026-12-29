//! Running a kernel over a number of items instead of whole workgroups.

use crate::ir::node::{IrBinOp, IrExpr, IrStmt};
use crate::ir::uniformity::check_compute_uniformity;
use crate::ir::{EntryKind, Module, Param, ParamKind};

/// Scalar param with the item count along `axis`.
fn count(axis: u32) -> String {
    format!("__items_{}", ["x", "y", "z"][axis as usize])
}

/// Axes that can end inside a workgroup: every axis the workgroup is wider than one along.
pub fn edge_axes(module: &Module) -> [bool; 3] {
    let EntryKind::Compute { local_size, .. } = module.entry.kind;
    local_size.map(|size| size > 1)
}

/// The kernel with threads past the last item left idle. It takes the item counts of
/// [`edge_axes`] as `u32` scalars after its own.
///
/// `Err` says why it only runs as whole workgroups: its threads work together.
pub fn edge(module: &Module) -> Result<Module, &'static str> {
    let mut out = module.clone();
    if !out.entry.shared.is_empty() {
        return Err("it has shared memory");
    }
    let mut inside: Option<IrExpr> = None;
    let u32_id = out.types.u32_id();
    for (axis, _) in (0..).zip(edge_axes(module)).filter(|(_, wide)| *wide) {
        out.entry.params.push(Param {
            name: count(axis),
            kind: ParamKind::Scalar(u32_id),
        });
        let below = binary(
            IrBinOp::Lt,
            IrExpr::GlobalId(axis),
            IrExpr::ScalarParam(count(axis)),
        );
        inside = Some(match inside {
            Some(before) => binary(IrBinOp::And, before, below),
            None => below,
        });
    }
    let Some(cond) = inside else {
        return Ok(out);
    };
    out.entry.body = vec![IrStmt::If {
        cond,
        then: out.entry.body,
        else_: None,
    }];
    // what may not sit in a divergent branch is what needs the whole workgroup
    check_compute_uniformity(&out.entry)
        .map_err(|_| "it has a barrier, a reduction or a subgroup operation")?;
    Ok(out)
}

fn binary(op: IrBinOp, lhs: IrExpr, rhs: IrExpr) -> IrExpr {
    IrExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::frontend::parser::parse_compute;

    fn edge_of(size: &str, body: &str) -> Result<Module, &'static str> {
        let src = format!(
            "@workgroup_size({size}) kernel k(x: device mut buffer<f32>, id: global_id) {{ {body} }}"
        );
        edge(&parse_compute(&src).map_err(|e| e.msg).unwrap())
    }

    #[test]
    fn only_wide_axes_get_a_count() {
        let scalars = |size: &str| {
            let module = edge_of(size, "x[id.x] = 1.0").unwrap();
            let names: Vec<_> = module.entry.params[1..]
                .iter()
                .map(|p| p.name.clone())
                .collect();
            names
        };
        assert_eq!(scalars("64"), ["__items_x"]);
        assert_eq!(scalars("8, 8"), ["__items_x", "__items_y"]);
        assert_eq!(scalars("1, 4"), ["__items_y"]);
        assert!(scalars("1").is_empty());
    }

    #[test]
    fn threads_that_work_together_need_whole_groups() {
        for body in [
            "shared s: array<f32, 4> x[id.x] = 1.0",
            "x[id.x] = 1.0 barrier()",
            "x[id.x] = workgroup_reduce_add(1.0)",
            "x[id.x] = subgroup_reduce_add(1.0)",
        ] {
            assert!(edge_of("64", body).is_err(), "{body}");
        }
    }
}
