"""Regression test: concurrent reads must never roll back another thread's uncommitted write."""
import threading

from agentguard.storage.store import Store


def test_reads_do_not_lose_concurrent_writes():
    store = Store("sqlite://")  # in-memory: all threads share ONE connection
    store.create_all()
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            store.list_runs(include_eval=True)
            store.metrics_summary()

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for i in range(200):
            store.create_run(f"run_{i}", "agent", "task", {}, "api")
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert len(store.list_runs(limit=500)) == 200
