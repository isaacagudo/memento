"""On-demand photo restoration: super-resolution and face restoration with local ONNX models (ADR 0013).

The models run either in this process (``LocalRunner``) or in ``memento worker`` on another machine
(``WorkerClient``); both take one decoded picture and return a new JPEG. Originals are never written.
"""
