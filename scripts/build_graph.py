"""Build and cache the code dependency graph (Layer 3).

Offline and cached by design: parse once per repository, persist the nodes and
edges, and rebuild only when the source changes. Rebuilding per request would
make every triage take seconds instead of milliseconds.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import _bootstrap  # noqa: F401
from app.database import SessionLocal, init_db
from app.ml.localization.graph_builder import build_graph
from app.ml.registry import ML
from app.models import DependencyEdge, DependencyNode, Project


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-id", type=int, default=1)
    args = ap.parse_args()

    init_db()
    db = SessionLocal()
    try:
        project = db.get(Project, args.project_id)
        if project is None:
            raise SystemExit(f"project {args.project_id} not found — run seed_db.py first")

        cg = build_graph(project.repo_path, project.language)
        print(f"parsed {project.repo_path}: {cg.stats}")

        db.query(DependencyEdge).filter(DependencyEdge.project_id == project.id).delete()
        db.query(DependencyNode).filter(DependencyNode.project_id == project.id).delete()
        db.commit()

        id_map: dict[str, int] = {}
        for key, node in cg.nodes.items():
            row = DependencyNode(
                project_id=project.id, node_key=key, node_type=node.node_type,
                file_path=node.file_path, lineno=node.lineno,
            )
            db.add(row)
            db.flush()
            id_map[key] = row.id

        for src, dst, data in cg.graph.edges(data=True):
            db.add(
                DependencyEdge(
                    project_id=project.id, src_node_id=id_map[src], dst_node_id=id_map[dst],
                    edge_type=data.get("edge_type", "calls"),
                )
            )

        project.graph_built_at = datetime.now(timezone.utc)
        db.commit()
        ML.set_graph(project.id, cg.graph)
        print(f"persisted {len(id_map)} nodes and {cg.graph.number_of_edges()} edges; graph cached")
    finally:
        db.close()


if __name__ == "__main__":
    main()
