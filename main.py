#!/usr/bin/env python3
"""
Command-line entry point for the SMS spam detection pipeline.
"""

import argparse
import sys

from spam_detector import SpamDetector, predict_message


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SMS Spam Detection ML pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                           Run the full pipeline
  python main.py --quick                   Run a faster pipeline
  python main.py --interactive             Train, then classify messages interactively
  python main.py -p "Win a prize now!"     Classify one message
        """,
    )
    parser.add_argument(
        "--quick",
        "-q",
        action="store_true",
        help="Skip optional exploratory output and feature-importance plots.",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Launch an interactive prediction prompt after training.",
    )
    parser.add_argument(
        "--predict",
        "-p",
        type=str,
        metavar="TEXT",
        help="Classify a single message and exit.",
    )
    return parser.parse_args()


def interactive_loop(sd: SpamDetector) -> None:
    """Classify messages typed by the user until they enter 'quit'."""
    print("\n" + "=" * 60)
    print("Interactive prediction mode")
    print('Type a message and press Enter, or type "quit" to exit.')
    print("=" * 60)
    for line in sys.stdin:
        msg = line.strip()
        if msg.lower() in ("quit", "exit", "q", ""):
            break
        result = sd.predict_message(msg)
        snippet = msg[:60] + ("..." if len(msg) > 60 else "")
        print(f'[{result}] "{snippet}"\n')


def demo_predictions(sd: SpamDetector) -> None:
    """Run a few example messages to demonstrate the classifier."""
    demo_messages = [
        "Hey, are we still meeting for lunch at 1?",
        "CONGRATULATIONS! You've won a $1000 Walmart gift card! Call now!",
        "Don't forget to pick up milk on your way home.",
        "URGENT: Your account has been compromised. Click here to verify.",
        "Can you send me the notes from today's class?",
        "Free entry into our prize draw! Text WIN to 8080 now!",
        "See you at the gym tomorrow morning.",
        "You have been selected for a FREE vacation to the Bahamas!",
    ]
    print("\n" + "=" * 60)
    print("Demo predictions")
    print("=" * 60)
    for msg in demo_messages:
        result = sd.predict_message(msg)
        print(f"[{result:4s}] {msg}")


def main() -> None:
    args = parse_args()

    if args.predict:
        result = predict_message(args.predict)
        print(f"Message: {args.predict}")
        print(f"Prediction: {result}")
        return

    sd = SpamDetector()
    sd.run_pipeline(quick=args.quick)
    demo_predictions(sd)

    if args.interactive:
        interactive_loop(sd)


if __name__ == "__main__":
    main()
