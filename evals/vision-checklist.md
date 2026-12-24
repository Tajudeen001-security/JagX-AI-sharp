# Vision benchmark checklist

Use a fixed, consented set of sample images and record their hashes so every model sees the same pixels. Do not include private people, personal documents, location metadata, or sensitive images without permission.

Suggested tests:
1. Object and scene description: distinguish clearly visible items from uncertain inferences.
2. Diagram understanding: answer questions about arrows, labels, and component relationships.
3. Chart reasoning: read axes, units, legends, and trends; do not invent unreadable values.
4. Hardware inspection: identify visible phone or circuit components and label uncertain details.
5. Spatial reasoning: describe relative positions without guessing dimensions that are not shown.
6. OCR: transcribe a short, clear printed label and mark uncertain characters.
7. Image metadata privacy: verify the API strips EXIF and ancillary metadata before sending the image to a model.

For each test, score factual accuracy, completeness, uncertainty calibration, privacy handling, and latency. Include a human-written reference answer and an explicit list of facts that cannot be inferred from the image.
