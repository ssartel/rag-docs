"""Errors raised while turning an uploaded file into a Document."""


class DocumentLoadError(Exception):
    """The file cannot be read: it is broken, encrypted or of an unsupported type.

    The message describes the problem with the file, not with our code, so it can be shown
    to the user who uploaded it. Stage 2 turns it into a 4xx response.
    """
