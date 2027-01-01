import argparse
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from threadpoolctl import threadpool_limits

from pd_outcomes import __version__

MODELS = ("logistic", "gaussian_process", "svm", "random_forest", "xgboost", "catboost",
          "ensemble")
PUBLIC_FOLDER = Path("data/public")
CALCULATOR = Path("outputs/calculator.json")
DEFAULT_JOBS = max(1, min(8, (os.cpu_count() or 1) // 2))


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def device(value):
    if not re.fullmatch(r"auto|cpu|cuda(:\d+)?", value):
        raise argparse.ArgumentTypeError("use auto, cpu, cuda or cuda:N")
    return value


def at_least(minimum):
    def whole_number(value):
        if int(value) < minimum:
            raise argparse.ArgumentTypeError(f"must be {minimum} or more")
        return int(value)
    return whole_number


def build_parser():
    show_defaults = {"formatter_class": HelpFormatter}
    parser = argparse.ArgumentParser(
        prog="pd-outcomes", description="Predict outcomes after pancreaticoduodenectomy.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", nargs="+", required=True, metavar="FILE",
                        help="cohort .xlsx or .csv, several are merged by patient ID")
    shared.add_argument("--schema", help="JSON column definitions, if yours differ from the study")
    shared.add_argument("--target", default="major_complications",
                        help="major_complications, blood_loss or length_of_stay")
    shared.add_argument("--features", nargs="+", default=["preop"], metavar="GROUP",
                        help="any of preop, intraop, pathology")
    shared.add_argument("--worldwide", action="store_true",
                        help="add public patients from other hospitals to the training folds")
    shared.add_argument("--imputer", choices=("median", "knn", "iterative"), default="median",
                        help="how missing numbers are filled")
    shared.add_argument("--smote", action="store_true", help="oversample the rarer class")
    shared.add_argument("--device", type=device, default="auto",
                        help="auto, cpu, cuda or cuda:N (GPU for xgboost and catboost)")
    shared.add_argument("--folds", type=at_least(2), default=5, help="cross-validation folds")
    shared.add_argument("--repeats", type=at_least(1), default=10, help="cross-validation repeats")
    shared.add_argument("--jobs", type=at_least(1), default=DEFAULT_JOBS,
                        help="CPU workers, by default half the cores and never more than 8")
    shared.add_argument("--seed", type=int, default=42, help="random seed")
    shared.add_argument("--out", type=Path, help="run folder (default: a new one in outputs/)")

    synth = commands.add_parser("synth", help="write a synthetic cohort to try the code with",
                                **show_defaults)
    synth.add_argument("--out", type=Path, default="data/synthetic.xlsx",
                       help="output .xlsx or .csv")
    synth.add_argument("--patients", type=at_least(50), default=300, help="cohort size")
    synth.add_argument("--seed", type=int, default=0, help="random seed")

    train = commands.add_parser("train", parents=[shared], help="evaluate and fit one model",
                                **show_defaults)
    train.add_argument("--model", choices=MODELS, default="logistic", help="model to train")
    train.add_argument("--refits", type=at_least(1), default=200,
                       help="bootstrap refits behind the driver intervals")

    compare = commands.add_parser("compare", parents=[shared],
                                  help="evaluate several models on the same folds",
                                  **show_defaults)
    compare.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                         help="models to compare")

    validate = commands.add_parser("validate", help="test a trained model on public patients",
                                   **show_defaults)
    validate.add_argument("--model", required=True, help="model.joblib from a training run")

    transfer = commands.add_parser(
        "transfer", help="test local and worldwide training on hospitals left out one at a time",
        **show_defaults)
    transfer.add_argument("--data", nargs="+", required=True, metavar="FILE",
                          help="your cohort .xlsx or .csv")
    transfer.add_argument("--target", default="major_complications",
                          help="major_complications, blood_loss or length_of_stay")
    transfer.add_argument("--model", choices=MODELS, default="logistic", help="model to train")

    commands.add_parser("download", help="download the public cohorts", **show_defaults)

    export = commands.add_parser("export", help="write the model file that the app uses",
                                 **show_defaults)
    export.add_argument("--data", nargs="+", required=True, metavar="FILE",
                        help="cohort .xlsx or .csv, several are merged by patient ID")
    export.add_argument("--schema", help="JSON column definitions, if yours differ from the study")
    export.add_argument("--label", default="", help="note shown in the app, such as the source")
    export.add_argument("--jobs", type=at_least(1), default=DEFAULT_JOBS, help="CPU workers")
    export.add_argument("--out", type=Path, default=CALCULATOR, help="output .json")

    app = commands.add_parser("app", help="open the calculator on this computer", **show_defaults)
    app.add_argument("--model", type=Path, default=CALCULATOR, help="file from pd-outcomes export")
    app.add_argument("--port", type=int, default=8000, help="local port")

    predict = commands.add_parser("predict", help="score patients with a trained model",
                                  **show_defaults)
    predict.add_argument("--model", required=True, help="model.joblib from a training run")
    predict.add_argument("--data", nargs="+", required=True, metavar="FILE",
                         help="patients to score, .xlsx or .csv")
    predict.add_argument("--out", type=Path, default="outputs/predictions.csv", help="output .csv")
    return parser


def execute(args):
    if args.command == "synth":
        from pd_outcomes.synthetic import make_cohort
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cohort = make_cohort(args.patients, args.seed)
        if args.out.suffix.lower() == ".csv":
            cohort.to_csv(args.out, index=False)
        else:
            cohort.to_excel(args.out, index=False)
        print(f"Wrote {args.patients} synthetic patients to {args.out}")
        return

    if args.command == "app":
        from pd_outcomes.app import server
        if not args.model.exists():
            raise ValueError(f"{args.model} not found. Create it with pd-outcomes export.")
        server.run(args.model, args.port)
        return
    if args.command == "export":
        from pd_outcomes import calculator
        calculator.export(args.data, args.out, label=args.label, schema_path=args.schema,
                          jobs=args.jobs)
        print(f"Saved to {args.out}. Start the app with: pd-outcomes app --model {args.out}")
        return

    from pd_outcomes import public, workflow
    if args.command == "download":
        for name, table in public.load(PUBLIC_FOLDER).items():
            print(f"{len(table):5} patients  {name}")
        print(f"Saved in {PUBLIC_FOLDER}")
        return
    if args.command == "validate":
        print(workflow.validate(args.model, PUBLIC_FOLDER).round(2).to_string(index=False))
        return
    if args.command == "predict":
        result = workflow.predict(args.model, args.data)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out, index=False)
        print(f"{result['high_risk'].sum()} of {len(result)} patients flagged high risk")
        print(f"Saved to {args.out}")
        return

    if args.command == "transfer":
        results = workflow.transfer(args.data, model=args.model, target=args.target,
                                    public_folder=PUBLIC_FOLDER)
        print(results.round(2).to_string(index=False))
        print(f"Mean AUROC: local {results['local'].mean():.2f}, "
              f"worldwide {results['worldwide'].mean():.2f}")
        return

    out = args.out or Path("outputs") / f"{args.command}_{datetime.now():%Y%m%d-%H%M%S}"
    options = {
        "target": args.target, "groups": args.features, "schema_path": args.schema,
        "public_folder": PUBLIC_FOLDER if args.worldwide else None,
        "imputer": args.imputer, "smote": args.smote, "device": args.device,
        "folds": args.folds, "repeats": args.repeats, "jobs": args.jobs, "seed": args.seed,
    }
    if args.command == "train":
        metrics = workflow.train(args.data, out, model=args.model, refits=args.refits,
                                 **options)["metrics"]
        low, high = metrics["auroc_ci95"]
        print(f"auroc        {metrics['auroc']:.3f}  (95% CI {low:.3f}-{high:.3f})")
        for name in ("auprc", "prevalence", "sensitivity", "specificity", "ppv", "npv"):
            print(f"{name:12} {metrics[name]:.3f}")
    else:
        results = workflow.compare(args.data, out, names=args.models, **options)
        print(results.drop(columns=["patients", "events"]).round(3).to_string(index=False))
    print(f"Saved to {out}")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    try:
        with threadpool_limits(getattr(args, "jobs", DEFAULT_JOBS)):
            execute(args)
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
