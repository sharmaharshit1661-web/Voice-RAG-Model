"""
build_index.py — Offline script to load MSMARCO-XI, chunk passages, embed,
and build FAISS + BM25 indices.

Usage:
    python scripts/build_index.py --languages hi,ta,en --strategy sentence_window
    python scripts/build_index.py --languages en --strategy passage_native --max-passages 5000
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_dataset

from app.schemas import Passage
from app.retrieval.index_builder import IndexBuilder
from app.retrieval.chunking import get_strategy
from app.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


LANG_PARQUET_MAP = {
    "as": "train/asmtrain.parquet",
    "bn": "train/bentrain.parquet",
    "gu": "train/gujtrain.parquet",
    "hi": "train/hintrain.parquet",
    "kn": "train/kantrain.parquet",
    "ml": "train/maltrain.parquet",
    "mr": "train/martrain.parquet",
    "ne": "train/neptrain.parquet",
    "or": "train/oritrain.parquet",
    "pa": "train/pantrain.parquet",
    "sa": "train/santrain.parquet",
    "ta": "train/tamtrain.parquet",
    "ur": "train/urdtrain.parquet",
}


def load_msmarco_xi_passages(
    languages: list[str],
    max_passages: int | None = None,
    cache_dir: str | None = None,
) -> list[Passage]:
    """
    Load passages from the MSMARCO-XI dataset (ai4bharat/MSMARCO-XI).

    Checks local downloaded parquet files in data/corpus/msmarco_xi first,
    falls back to HuggingFace datasets library, and finally to synthetic samples.
    """
    passages: list[Passage] = []
    local_corpus_dir = Path("data/corpus/msmarco_xi")

    for lang in languages:
        logger.info(f"Loading MSMARCO-XI passages for language: {lang}")
        count = 0
        loaded_from_local = False

        # 1. Check local parquet file first
        if lang in LANG_PARQUET_MAP:
            parquet_rel = LANG_PARQUET_MAP[lang]
            local_parquet = local_corpus_dir / parquet_rel
            if local_parquet.exists():
                try:
                    import pyarrow.parquet as pq
                    logger.info(f"Streaming from local parquet file: {local_parquet}")
                    pf = pq.ParquetFile(str(local_parquet))
                    for batch in pf.iter_batches(batch_size=500):
                        if max_passages and count >= max_passages:
                            break
                        df_batch = batch.to_pandas()
                        for idx, row in df_batch.iterrows():
                            if max_passages and count >= max_passages:
                                break
                            row_passages = row.get("passages", {})
                            passage_texts = []
                            if isinstance(row_passages, dict):
                                # Check for translated passages first for Indic, or passage_text
                                passage_texts = row_passages.get("Translated_passages", [])
                                if len(passage_texts) == 0:
                                    passage_texts = row_passages.get("passage_text", [])
                            elif isinstance(row.get("Translated_passages"), (list, np.ndarray)):
                                passage_texts = row.get("Translated_passages")
                            elif isinstance(row.get("passage_text"), (list, np.ndarray)):
                                passage_texts = row.get("passage_text")

                            for p_idx, p_text in enumerate(passage_texts):
                                if max_passages and count >= max_passages:
                                    break
                                if isinstance(p_text, str) and p_text.strip():
                                    passages.append(
                                        Passage(
                                            passage_id=f"{lang}_{idx}_{p_idx}",
                                            text=p_text.strip(),
                                            source_lang=lang,
                                            target_lang=lang,
                                        )
                                    )
                                    count += 1
                    logger.info(f"Loaded {count} passages for {lang} from local parquet")
                    loaded_from_local = True
                except Exception as e:
                    logger.warning(f"Error reading local parquet for {lang}: {e}")

        if loaded_from_local:
            continue

        # 2. Try loading from HuggingFace datasets library
        try:
            if lang in LANG_PARQUET_MAP:
                parquet_file = LANG_PARQUET_MAP[lang]
                logger.info(f"Loading ai4bharat/MSMARCO-XI parquet file from HF: {parquet_file}")
                ds = load_dataset(
                    "ai4bharat/MSMARCO-XI",
                    data_files={"train": parquet_file},
                    split="train",
                    cache_dir=cache_dir,
                )
            else:
                logger.info("Loading ai4bharat/MSMARCO-XI directly via load_dataset")
                ds_full = load_dataset(
                    "ai4bharat/MSMARCO-XI",
                    split="train",
                    cache_dir=cache_dir,
                )
                if "target_lang" in ds_full.column_names:
                    ds = ds_full.filter(lambda x: x["target_lang"] == lang)
                else:
                    ds = ds_full

            for idx, row in enumerate(ds):
                if max_passages and count >= max_passages:
                    break

                row_passages = row.get("passages", {})
                passage_texts = []
                if isinstance(row_passages, dict):
                    passage_texts = row_passages.get("Translated_passages", []) or row_passages.get("passage_text", [])
                elif isinstance(row.get("passage_text"), list):
                    passage_texts = row.get("passage_text", [])
                elif isinstance(row.get("text"), str):
                    passage_texts = [row.get("text")]

                for p_idx, p_text in enumerate(passage_texts):
                    if max_passages and count >= max_passages:
                        break
                    if isinstance(p_text, str) and p_text.strip():
                        passages.append(
                            Passage(
                                passage_id=f"{lang}_{idx}_{p_idx}",
                                text=p_text.strip(),
                                source_lang=lang,
                                target_lang=lang,
                            )
                        )
                        count += 1

            logger.info(f"Loaded {count} passages for {lang}")

        except Exception as e:
            logger.warning(f"Could not load MSMARCO-XI for {lang}: {e}")
            logger.info(f"Generating synthetic sample passages for {lang}")
            passages.extend(_generate_sample_passages(lang, max_passages or 100))

    logger.info(f"Total passages loaded: {len(passages)}")
    return passages


def _generate_sample_passages(lang: str, count: int = 100) -> list[Passage]:
    """Generate synthetic sample passages for development when dataset is unavailable."""
    sample_topics = {
        "en": [
            "The capital of India is New Delhi. It serves as the seat of the Government of India. The city was designed by British architects Edwin Lutyens and Herbert Baker in the early 20th century.",
            "The Taj Mahal is a white marble mausoleum located in Agra, India. It was built by Mughal emperor Shah Jahan in memory of his wife Mumtaz Mahal. It is considered one of the Seven Wonders of the World.",
            "The Indian Space Research Organisation (ISRO) is the space agency of the Government of India. It was established in 1969 and has its headquarters in Bengaluru. ISRO has successfully launched numerous satellites and interplanetary missions.",
            "The Indian economy is one of the largest in the world by GDP. Key sectors include agriculture, manufacturing, and services. India is known for its IT industry, with major tech hubs in Bengaluru, Hyderabad, and Pune.",
            "The Ganges is a sacred river in India that flows through the northern plains. It originates from the Gangotri glacier in the Himalayas and empties into the Bay of Bengal. The river is considered holy in Hinduism.",
            "Cricket is the most popular sport in India. The Board of Control for Cricket in India (BCCI) governs the sport. India has won the Cricket World Cup multiple times.",
            "Ayurveda is an ancient Indian system of medicine that originated over 5,000 years ago. It emphasizes balance between body, mind, and spirit. Common Ayurvedic practices include herbal remedies, yoga, and meditation.",
            "The Indian Constitution was adopted on November 26, 1949, and came into effect on January 26, 1950. It is the longest written constitution in the world. Dr. B.R. Ambedkar is known as the Father of the Indian Constitution.",
            "Bollywood is the informal name for the Hindi-language film industry based in Mumbai. It is one of the largest film industries in the world by number of films produced. Bollywood movies are known for their musical elements.",
            "The Himalayas are a mountain range in South Asia separating the plains of the Indian subcontinent from the Tibetan Plateau. Mount Everest, the highest peak in the world, is located in the Himalayas.",
        ],
        "hi": [
            "भारत की राजधानी नई दिल्ली है। यह भारत सरकार की सीट के रूप में कार्य करती है। इस शहर को 20वीं सदी की शुरुआत में ब्रिटिश वास्तुकारों एडविन लुटियंस और हर्बर्ट बेकर ने डिजाइन किया था।",
            "ताज महल आगरा, भारत में स्थित एक सफेद संगमरमर का मकबरा है। इसे मुगल सम्राट शाहजहाँ ने अपनी पत्नी मुमताज महल की याद में बनवाया था। इसे विश्व के सात अजूबों में से एक माना जाता है।",
            "भारतीय अंतरिक्ष अनुसंधान संगठन (इसरो) भारत सरकार की अंतरिक्ष एजेंसी है। इसकी स्थापना 1969 में हुई थी और इसका मुख्यालय बेंगलुरु में है। इसरो ने कई उपग्रहों और अंतरग्रहीय मिशनों को सफलतापूर्वक लॉन्च किया है।",
            "गंगा भारत की एक पवित्र नदी है जो उत्तरी मैदानों से होकर बहती है। यह हिमालय में गंगोत्री ग्लेशियर से निकलती है और बंगाल की खाड़ी में गिरती है।",
            "क्रिकेट भारत में सबसे लोकप्रिय खेल है। भारतीय क्रिकेट कंट्रोल बोर्ड (बीसीसीआई) इस खेल को नियंत्रित करता है। भारत ने कई बार क्रिकेट विश्व कप जीता है।",
        ],
        "ta": [
            "இந்தியாவின் தலைநகரம் புது தில்லி ஆகும். இது இந்திய அரசாங்கத்தின் இருக்கையாக செயல்படுகிறது. இந்த நகரம் 20ம் நூற்றாண்டின் தொடக்கத்தில் பிரிட்டிஷ் கட்டிடக் கலைஞர்களால் வடிவமைக்கப்பட்டது.",
            "தாஜ் மஹால் இந்தியாவின் ஆக்ராவில் அமைந்துள்ள ஒரு வெள்ளை பளிங்குக் கல் கல்லறை ஆகும். இது முகலாய பேரரசர் ஷாஜஹான் தனது மனைவி முமதாஜ் மஹாலின் நினைவாக கட்டியது.",
            "இந்திய விண்வெளி ஆராய்ச்சி நிறுவனம் (இஸ்ரோ) இந்திய அரசாங்கத்தின் விண்வெளி நிறுவனம் ஆகும். இது 1969 இல் நிறுவப்பட்டது மற்றும் பெங்களூரில் தலைமையகம் கொண்டுள்ளது.",
            "கிரிக்கெட் இந்தியாவில் மிகவும் பிரபலமான விளையாட்டு ஆகும். இந்திய கிரிக்கெட் கட்டுப்பாட்டு வாரியம் (பிசிசிஐ) இந்த விளையாட்டை நிர்வகிக்கிறது.",
            "கங்கை இந்தியாவின் புனித நதி ஆகும், இது வடக்கு சமவெளிகள் வழியாக பாய்கிறது. இது இமயமலையில் உள்ள கங்கோத்ரி பனிப்பாறையிலிருந்து உற்பத்தியாகிறது.",
        ],
    }

    passages: list[Passage] = []
    topics = sample_topics.get(lang, sample_topics["en"])

    for i in range(min(count, len(topics) * 10)):
        topic_idx = i % len(topics)
        passages.append(
            Passage(
                passage_id=f"sample_{lang}_{i}",
                text=topics[topic_idx],
                source_lang=lang,
                target_lang=lang,
            )
        )

    return passages


def main():
    parser = argparse.ArgumentParser(description="Build FAISS + BM25 indices for Voice RAG")
    parser.add_argument(
        "--languages",
        type=str,
        default=None,
        help="Comma-separated language codes (e.g. hi,ta,en). Default: from .env",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help="Chunking strategy name. Default: from .env",
    )
    parser.add_argument(
        "--all-strategies",
        action="store_true",
        help="Build indices for ALL chunking strategies (for comparison)",
    )
    parser.add_argument(
        "--max-passages",
        type=int,
        default=None,
        help="Max passages per language (for quick testing)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for indices. Default: from .env",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size",
    )

    args = parser.parse_args()
    settings = get_settings()

    languages = (args.languages or settings.target_languages).split(",")
    languages = [l.strip() for l in languages]
    output_dir = Path(args.output_dir or settings.index_dir)
    cache_dir = settings.corpus_cache_dir

    logger.info(f"Languages: {languages}")
    logger.info(f"Output dir: {output_dir}")

    # Load passages
    passages = load_msmarco_xi_passages(
        languages=languages,
        max_passages=args.max_passages,
        cache_dir=cache_dir,
    )

    if not passages:
        logger.error("No passages loaded. Aborting.")
        sys.exit(1)

    # Determine strategies to build
    if args.all_strategies:
        from app.retrieval.chunking import STRATEGY_REGISTRY
        strategy_names = list(STRATEGY_REGISTRY.keys())
    else:
        strategy_names = [(args.strategy or settings.active_chunking_strategy)]

    # Load embedding model once (shared across strategies)
    from sentence_transformers import SentenceTransformer
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    model = SentenceTransformer(settings.embedding_model)

    for strategy_name in strategy_names:
        logger.info(f"\n{'='*60}")
        logger.info(f"Building index with strategy: {strategy_name}")
        logger.info(f"{'='*60}")

        strategy = get_strategy(strategy_name)

        # For semantic chunking, inject the embedding function
        if hasattr(strategy, 'set_embedding_fn'):
            strategy.set_embedding_fn(
                lambda texts: model.encode(texts, normalize_embeddings=True)
            )

        builder = IndexBuilder(strategy=strategy, embedding_model=model)
        stats = builder.build(passages, output_dir, batch_size=args.batch_size)

        logger.info(f"✅ Index built: {stats}")

    logger.info("\n✅ All indices built successfully!")


if __name__ == "__main__":
    main()
