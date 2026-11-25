#!/usr/bin/env python3
"""Run one scenario, a motion suite or an explicit parameter comparison."""
import argparse
import csv
from copy import deepcopy
from datetime import datetime
from itertools import product
import json
from pathlib import Path
import sys

from simulator.config import DEFAULT_CONFIG, METHODS, load_config, set_value, validate
from simulator.engine import simulate
from simulator.ros_source import parameter_audit
from simulator.targets import MODES

ROOT = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description="视觉 ISB-NMPC / PNG 数值仿真，无需 ROS/PX4/Gazebo")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("gui", "run", "batch", "sweep", "check-params", "compare-scale"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        cmd.add_argument("--controller", choices=METHODS, help="选择控制器及匹配飞机模型")
        cmd.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
        cmd.add_argument("--out", type=Path, help="结果目录；默认 outputs/时间戳_命令")
        cmd.add_argument("--no-plots", action="store_true")
        cmd.add_argument("--replay", action="store_true", help="输出带时间滑块的离线 HTML 轨迹回放")
        if name in ("run", "gui"):
            cmd.add_argument("--motion", choices=MODES)
            cmd.add_argument("--autoplay", action="store_true", help="窗口打开后立即开始")
        if name == "run":
            cmd.add_argument("--live", action="store_true", help="打开实时窗口，同 gui")
        if name in ("batch", "sweep", "compare-scale"):
            cmd.add_argument("--motions", nargs="+", choices=("all", *MODES), default=["all"])
            cmd.add_argument("--seeds", nargs="+", type=int, help="随机运动复现实验，可指定多个种子")
        if name == 'compare-scale':
            from simulator.scale_comparison import VARIANTS
            cmd.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS)[:5])
        if name == "sweep":
            cmd.add_argument("--param", required=True, help="例如 controller.kz")
            cmd.add_argument("--values", nargs="+", type=float, required=True)
    return p


def report(summary, prefix=""):
    event = summary.get("failure_reason") or (f"成功 {summary['hit_time_s']:.3f}s" if summary["hit"] else "时限内未成功")
    print(f"{prefix}{summary['controller_method']} / {summary['target_mode']}: {event} | 最近距离 {summary['minimum_distance_m']:.3f}m"
          f" | 视场内时间 {summary['fov_time_fraction']:.1%}", flush=True)


def export(result, directory, args):
    result.save(directory)
    if not args.no_plots:
        from simulator.plotting import plot_result
        plot_result(result, directory)
    if args.replay:
        from simulator.replay import save_replay
        save_replay(result, directory)


def main(argv=None):
    args = parser().parse_args(["gui"] if argv is None and len(sys.argv) == 1 else argv)
    overrides = list(args.set)
    if args.controller:
        if not any(x.startswith("plant.model=") for x in overrides):
            overrides.append("plant.model=auto")
        overrides.append(f"controller.method={args.controller}")
    config = load_config(args.config, overrides)
    out = args.out or ROOT / "outputs" / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{args.command}"
    audit = parameter_audit(config)
    print("原 launch 参数核对："+("ISB-NMPC 使用独立控制律和四旋翼模型" if config["controller"]["method"] != "png" else "一致" if audit["identical"] else
          "包含实验覆盖 " + ", ".join(d["name"] for d in audit["differences"])), flush=True)
    if args.command == "check-params":
        out.mkdir(parents=True, exist_ok=True)
        (out/"parameter_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"核对详情：{(out/'parameter_audit.json').resolve()}")
        return 0 if audit["identical"] else 1
    if args.command == 'compare-scale':
        from simulator.scale_comparison import compare
        compare(config, out, MODES if 'all' in args.motions else args.motions,
                args.seeds or [config['simulation']['seed']], args.variants,
                plots=not args.no_plots, replay=args.replay)
        print(f'配对实验已保存：{out.resolve()}')
        return 0
    if args.command in ("run", "gui"):
        if args.motion:
            config["target"]["mode"] = args.motion
        if args.command == "gui" or args.live:
            from simulator.live import open_live
            open_live(config, out, autoplay=args.autoplay)
            return 0
        result = simulate(config)
        export(result, out, args)
        report(result.summary)
    else:
        motions = MODES if "all" in args.motions else args.motions
        seeds = args.seeds or [config["simulation"]["seed"]]
        values = args.values if args.command == "sweep" else [None]
        # Validate every variant before writing partial output.
        variants = []
        for value, mode, seed in product(values, motions, seeds):
            c = deepcopy(config)
            if value is not None:
                set_value(c, args.param, value)
            c["target"]["mode"] = mode
            c["simulation"]["seed"] = seed
            validate(c)
            variants.append((value, c))
        rows = []
        for index, (value, c) in enumerate(variants):
            result = simulate(c)
            # Index avoids duplicate folder names for repeated motions/values/seeds.
            folder = out / f"{index:03d}_{c['target']['mode']}_seed{c['simulation']['seed']}"
            export(result, folder, args)
            row = dict(result.summary)
            row["result_directory"] = folder.name
            if value is not None:
                row.update(parameter=args.param, parameter_value=value)
            rows.append(row)
            report(row, f"[{index+1}/{len(variants)}] ")
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with open(out / "comparison.json", "w", encoding="utf-8") as stream:
            json.dump(rows, stream, ensure_ascii=False, indent=2, allow_nan=False)
        if not args.no_plots:
            from simulator.plotting import plot_comparison
            plot_comparison(rows, out, parameter=args.param if args.command == "sweep" else None)
    print(f"结果已保存：{out.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as error:
        print(f"配置或文件错误：{error}", file=sys.stderr)
        sys.exit(2)
