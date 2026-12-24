"""Errors raised while turning an uploaded file into a Document."""


class DocumentLoadError(Exception):
    """The file cannot be read: it is broken, encrypted or of an unsupported type.

    The message describes the problem with the file, not with our code, so it can be shown
    to the user who uploaded it. The API turns it into a 4xx response.
    """


class UnsupportedFileTypeError(DocumentLoadError):
    """No parser handles the file's extension.

    A separate class because the API answers it differently: 415 Unsupported Media Type,
    checked before the file is read, instead of 422 for a file that is broken.
    """
