# Speaker diarization

**Last updated:** 2026-12-19

Diarization identifies who spoke when in a recording.

## Language

**Execution mode** selects how a recording is processed. CPU is the default for diarization. MIGraphX uses AMD hardware for embeddings, while CUDA and CUDA Fast target NVIDIA hardware. Fast mode uses a longer step between windows.

**Segmentation** identifies speech activity within each audio window. A **speaker embedding** represents the voice of one speaker in that window so voices can be matched across windows.

**Speaker turn** is a time interval attributed to one speaker. Turns from different speakers may overlap.

**Segmentation window** is a ten-second slice of audio. The **step** is the time between the starts of adjacent windows. A final partial window can include silence after the recording ends.

**Embedding session** is a loaded model ready to produce speaker embeddings. A batched session accepts multiple inputs together. A split model separates audio features from the speaker-specific calculation called the **tail**.

**Speaker mask** identifies the frames attributed to one speaker. **Multi-mask embedding** uses several speaker masks with the same audio features to produce separate embeddings.

**Clean mask** keeps only frames without overlapping speech. When too little speech remains, the full speaker mask is used.

**Split embedding batch** groups speaker masks for one tail calculation. Several speakers from a window can share its audio features, even when their masks fall into different batches.
