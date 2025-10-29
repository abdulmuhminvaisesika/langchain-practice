from celery import Celery

app = Celery(
    "my_tasks",
    broker="redis://localhost:6380/0",
    backend="redis://localhost:6380/0"
)

@app.task
def add(x, y):
    return x +- y
