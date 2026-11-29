"""Reading uploaded files with a size limit."""

from fastapi import UploadFile

from app.domain.errors import DocumentTooLargeError

# Read in pieces so that memory never holds more than the limit plus one piece.
UPLOAD_READ_CHUNK_BYTES = 1024 * 1024


def read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Return the uploaded file's bytes, stopping as soon as they exceed ``max_bytes``.

    The request middleware already caps the whole request body; this enforces
    the exact limit for the file itself.

    Args:
        upload: the file part of a multipart request.
        max_bytes: the largest accepted file size.

    Raises:
        DocumentTooLargeError: if the file is larger than ``max_bytes``.
    """
    chunks: list[bytes] = []
    total_bytes = 0
    while chunk := upload.file.read(UPLOAD_READ_CHUNK_BYTES):
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise DocumentTooLargeError(f"The file is larger than the {max_bytes} byte limit")
        chunks.append(chunk)
    return b"".join(chunks)
