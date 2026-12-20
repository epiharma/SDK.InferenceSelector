"""Train, evaluate, and optionally save a synthetic demonstration classifier."""

import argparse

from inference_selector import Router
from inference_selector.classifiers.ml import MLClassifier, TrainingExample


def example(text: str, domain: str, task: str) -> TrainingExample:
    return TrainingExample(text=text, domains=frozenset({domain}), task_types=frozenset({task}))


TRAINING = (
    example("Translate this Spanish sentence into German.", "language", "translation"),
    example("Przetłumacz krótki wiersz na angielski.", "language", "translation"),
    example("Debug the intermittent build exception.", "software", "debugging"),
    example("Diagnose why the Python worker throws TypeError.", "software", "debugging"),
    example("Prove that the sequence is monotone.", "mathematics", "reasoning"),
    example("Derive a closed form for this sum.", "mathematics", "reasoning"),
)
HELD_OUT = (
    example("Translate this phrase into Spanish.", "language", "translation"),
    example("Debug the Python startup error.", "software", "debugging"),
    example("Prove that this series converges.", "mathematics", "reasoning"),
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save")
    args = parser.parse_args()
    backend = MLClassifier.train(TRAINING, validation=HELD_OUT)
    print("Synthetic holdout metrics:", backend.evaluate(HELD_OUT).model_dump_json())
    print(Router(classifier=backend).classify("Translate this phrase to Polish").model_dump_json())
    if args.save:
        backend.save(args.save)
