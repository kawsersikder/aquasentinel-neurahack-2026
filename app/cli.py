"""Documented CLI for AquaSentinel baseline load, scenario replay, invalid/holdout ingest, and audit export."""

from __future__ import annotations

import argparse
import json
import sys

from app.cases import export_cases_audit, verify_audit_chain
from app.pipeline import AquaSentinelPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AquaSentinel CLI (NSUCEC NeuraHack 2026)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("load-baseline", help="Reset DB and load Data_Pack baseline + 28d history")

    p_rep = sub.add_parser("replay", help="Replay scenario a, b, c, b+c, d, or e")
    p_rep.add_argument("--scenario", required=True, choices=["a", "b", "c", "bc", "b+c", "d", "e"])
    p_rep.add_argument("--reset", action="store_true", help="Reset to baseline before replaying")

    sub.add_parser("test-invalid", help="Run samples/invalid_ingest.csv validation check")
    sub.add_parser("test-holdout", help="Run samples/holdout_injection.csv partial-channel check")
    sub.add_parser("verify-audit", help="Verify cryptographic SHA-256 hash chain across audit log")
    sub.add_parser("queue", help="Print current ranked 8-DMA queue summary")

    p_exp = sub.add_parser("export-audit", help="Export work orders & audit log")
    p_exp.add_argument("--format", choices=["json", "csv"], default="json")

    args = parser.parse_args(argv)
    pipe = AquaSentinelPipeline()
    pipe.initialize(force_reload=(args.command == "load-baseline"))

    if args.command == "load-baseline":
        q, _ = pipe.get_queue_and_schedule()
        print(json.dumps({"loaded": True, "dmas_ranked": len(q["items"])}, indent=2))
    elif args.command == "replay":
        res = pipe.run_scenario(args.scenario, reset_first=args.reset)
        q, _ = pipe.get_queue_and_schedule()
        summary = [
            {
                "rank": x["rank"],
                "dma_id": x["dma_id"],
                "pattern": x["role1"]["top_pattern"],
                "pi_leak": x["fusion"]["pi_leak"],
                "conf": x["fusion"]["confidence"],
                "tier": x["fusion"]["action_tier"],
            }
            for x in q["items"]
        ]
        print(json.dumps({"replay": res, "ranked_queue": summary}, indent=2))
    elif args.command == "test-invalid":
        print(json.dumps(pipe.run_invalid_ingest_test(), indent=2))
    elif args.command == "test-holdout":
        res = pipe.run_holdout_ingest_test()
        q, _ = pipe.get_queue_and_schedule()
        brd = next(x for x in q["items"] if x["dma_id"] == "DMA-BRD-005")
        utt = next(x for x in q["items"] if x["dma_id"] == "DMA-UTT-011")
        print(json.dumps({
            "ingest": res,
            "DMA-BRD-005": {"pattern": brd["role1"]["top_pattern"], "loss_kl_d": brd["role1"]["estimated_loss_m3_day"], "act_allowed": brd["fusion"]["act_allowed"]},
            "DMA-UTT-011": {"pattern": utt["role1"]["top_pattern"], "loss_kl_d": utt["role1"]["estimated_loss_m3_day"]},
        }, indent=2))
    elif args.command == "verify-audit":
        print(json.dumps(verify_audit_chain(pipe.db), indent=2))
    elif args.command == "queue":
        q, sched = pipe.get_queue_and_schedule()
        print(json.dumps({"queue": q, "schedule": sched}, indent=2, ensure_ascii=False))
    elif args.command == "export-audit":
        _, body = export_cases_audit(pipe.db, fmt=args.format)
        print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
