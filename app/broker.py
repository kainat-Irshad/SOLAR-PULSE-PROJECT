import time

import pika

from app.config import DLQ, DLX, QUEUE, RABBITMQ_URL


def connect(retries=30):
    for attempt in range(retries):
        try:
            connection = pika.BlockingConnection(pika.URLParameters(RABBITMQ_URL))
            break
        except pika.exceptions.AMQPConnectionError:
            if attempt == retries - 1:
                raise
            time.sleep(2)
    channel = connection.channel()
    channel.exchange_declare(DLX, "fanout", durable=True)
    channel.queue_declare(DLQ, durable=True)
    channel.queue_bind(DLQ, DLX)
    channel.queue_declare(QUEUE, durable=True, arguments={"x-dead-letter-exchange": DLX})
    channel.confirm_delivery()
    return connection, channel


def publish(channel, body: bytes, attempts=0):
    channel.basic_publish("", QUEUE, body, pika.BasicProperties(
        delivery_mode=2, content_type="application/json",
        headers={"x-attempts": attempts}), mandatory=True)
