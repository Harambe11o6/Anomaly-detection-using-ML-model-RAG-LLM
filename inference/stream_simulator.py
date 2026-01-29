import time
from inference.explain_transaction import get_random_transaction, explain_transaction


def run_stream(interval=2):
    print("📡 Starting live fraud stream...\nPress CTRL+C to stop\n")

    while True:
        tx = get_random_transaction()
        result = explain_transaction(tx)

        print("────────────────────────────────")
        print(f"Fraud Score   : {result['score']:.2f}")
        print(f"Threshold     : {result['threshold']}")
        print(f"Flagged Fraud : {result['is_fraud']}")
        print("🧠 Explanation:")
        print(result["explanation"])
        print("────────────────────────────────\n")

        time.sleep(interval)


if __name__ == "__main__":
    run_stream()
