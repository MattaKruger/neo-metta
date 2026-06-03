from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import Index
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Column, Field, Relationship, SQLModel


class Track(SQLModel, table=True):
    __tablename__ = "tracks"

    id: int | None = Field(default=None, primary_key=True)
    file_path: str = Field(unique=True, index=True)

    # --- identity ---
    title: str = Field(index=True)
    artist: str = Field(index=True)
    album_artist: str | None = None
    album: str | None = Field(default=None, index=True)
    track_number: int | None = None
    disc_number: int | None = None
    date: str | None = None  # "2018-09-21" or "2018" — string to handle both

    # --- release ---
    label: str | None = None
    catalog_number: str | None = None
    isrc: str | None = Field(default=None, max_length=12)
    barcode: str | None = None
    release_country: str | None = Field(default=None, max_length=2)
    release_type: str | None = None  # album / single / ep / compilation
    media: str | None = None  # Digital Media / CD / Vinyl …
    url: str | None = None

    # --- IDs ---
    musicbrainz_track_id: str | None = Field(default=None, max_length=36, index=True)
    acoustid_id: str | None = Field(default=None, max_length=36)

    # --- audio ---
    duration: float = 0.0  # seconds
    sample_rate: int = 0  # Hz
    channels: int = 0
    bits_per_sample: int = 0
    bpm: float | None = None
    key: str | None = Field(default=None, max_length=3)  # e.g. "D#"
    key_scale: str | None = Field(default=None, max_length=10)  # major / minor
    camelot_key: str | None = Field(default=None, max_length=3)  # e.g. "8A"

    # --- genre / mood (human tags) ---
    genre: str | None = None

    # --- AcousticBrainz ML ---
    # Binary classifier winners, e.g. "DANCEABLE", "ELECTRONIC", "BRIGHT"
    ab_danceability: str | None = None
    ab_timbre: str | None = None  # BRIGHT / DARK
    ab_tonal_atonal: str | None = None  # TONAL / ATONAL
    ab_voice_instrumental: str | None = None
    ab_mood_acoustic: str | None = None
    ab_mood_aggressive: str | None = None
    ab_mood_electronic: str | None = None
    ab_mood_happy: str | None = None
    ab_mood_party: str | None = None
    ab_mood_relaxed: str | None = None
    ab_mood_sad: str | None = None
    # Top genre per classifier
    ab_genre_dortmund: str | None = None
    ab_genre_electronic: str | None = None
    ab_genre_rosamerica: str | None = None
    # Full probability distributions (all classifiers)
    ab_analysis: dict | None = Field(default=None, sa_column=Column(JSONB))

    # --- pipeline ---
    processing_status: str = Field(default="pending", index=True)

    # --- timestamps ---
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    audio_features: AudioFeatures | None = Relationship(back_populates="track")


class AudioFeatures(SQLModel, table=True):
    __tablename__ = "audio_features"

    __table_args__ = (
        Index(
            "idx_af_mfcc",
            "mfcc_vector",
            postgresql_using="hnsw",
            postgresql_ops={"mfcc_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_chroma",
            "chroma_vector",
            postgresql_using="hnsw",
            postgresql_ops={"chroma_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_mel_bands",
            "mel_bands_vector",
            postgresql_using="hnsw",
            postgresql_ops={"mel_bands_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_spectral_contrast",
            "spectral_contrast_vector",
            postgresql_using="hnsw",
            postgresql_ops={"spectral_contrast_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_chroma_cqt",
            "chroma_cqt_vector",
            postgresql_using="hnsw",
            postgresql_ops={"chroma_cqt_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_chroma_stft",
            "chroma_stft_vector",
            postgresql_using="hnsw",
            postgresql_ops={"chroma_stft_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_tonnetz",
            "tonnetz_vector",
            postgresql_using="hnsw",
            postgresql_ops={"tonnetz_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_clamp",
            "clamp_embeddings",
            postgresql_using="hnsw",
            postgresql_ops={"clamp_embeddings": "vector_cosine_ops"},
        ),
        Index(
            "idx_af_genre",
            "genre_vector",
            postgresql_using="hnsw",
            postgresql_ops={"genre_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_mood",
            "mood_vector",
            postgresql_using="hnsw",
            postgresql_ops={"mood_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_tonal",
            "tonal_vector",
            postgresql_using="hnsw",
            postgresql_ops={"tonal_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_combined",
            "combined_vector",
            postgresql_using="hnsw",
            postgresql_ops={"combined_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_discogs_genre",
            "discogs_genre_vector",
            postgresql_using="hnsw",
            postgresql_ops={"discogs_genre_vector": "vector_l2_ops"},
        ),
        Index(
            "idx_af_bar_energy",
            "bar_energy_vector",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 200},
            postgresql_ops={"bar_energy_vector": "vector_l2_ops"},
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    track_id: int = Field(foreign_key="tracks.id", unique=True, index=True)

    # --- signal features ---
    rms_mean: float = 0.0
    rms_std: float = 0.0
    rms_dynamic_range: float = 0.0

    beat_count: float | None = None
    beat_regularity: float | None = None
    first_beat_seconds: float | None = None  # downbeat anchor for bar 1
    bpm_stability: float | None = None

    zcr_mean: float = 0.0
    zcr_std: float = 0.0
    zcr_max: float = 0.0

    onset_strength_mean: float = 0.0
    onset_strength_std: float = 0.0
    onset_strength_max: float = 0.0

    spectral_centroid_hz: float = 0.0
    spectral_rolloff_hz: float = 0.0
    spectral_bandwidth_hz: float = 0.0
    spectral_flatness: float = 0.0

    harmonic_ratio: float = 0.0
    percussive_ratio: float = 0.0

    key_confidence: float | None = Field(default=None, ge=0, le=1)
    key_correlation: float | None = Field(default=None, ge=0, le=1)

    lufs_integrated: float | None = None
    lufs_range: float | None = None
    sub_bass_energy: float | None = None
    low_mid_energy: float | None = None
    kick_presence: float | None = None

    # --- raw feature vectors ---
    mfcc_vector: list = Field(sa_column=Column(Vector(13)))
    chroma_vector: list = Field(sa_column=Column(Vector(12)))
    mel_bands_vector: list = Field(sa_column=Column(Vector(20)))
    spectral_contrast_vector: list = Field(sa_column=Column(Vector(7)))
    chroma_cqt_vector: list = Field(sa_column=Column(Vector(12)))
    chroma_stft_vector: list = Field(sa_column=Column(Vector(12)))
    tonnetz_vector: list = Field(sa_column=Column(Vector(6)))

    # --- semantic embeddings ---
    clamp_embeddings: list = Field(sa_column=Column(Vector(1024)))  # CLaMP 3
    genre_vector: list | None = Field(default=None, sa_column=Column(Vector(400)))
    mood_vector: list | None = Field(default=None, sa_column=Column(Vector(10)))
    tonal_vector: list | None = Field(default=None, sa_column=Column(Vector(10)))
    combined_vector: list | None = Field(default=None, sa_column=Column(Vector(10)))
    discogs_genre_vector: list | None = Field(default=None, sa_column=Column(Vector(400)))
    bar_energy_vector: list | None = Field(default=None, sa_column=Column(Vector(128)))

    # --- timestamps ---
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    track: Track | None = Relationship(back_populates="audio_features")
