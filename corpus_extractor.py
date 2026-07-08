"""
Aufruf:
    python corpus_extractor.py                  # Standard (4 Worker)
    python corpus_extractor.py --workers 8      # mehr Worker
    python corpus_extractor.py --client api --api-mode async --workers 2
    python corpus_extractor.py --retry-failed   # Fehler erneut versuchen
    python corpus_extractor.py --no-vlm         # ohne VLM-Fallback
    python corpus_extractor.py --client local   # lokale Docling-Pipeline statt API

Ausgabe-Struktur:
    data/0/983630879.pdf  →  extracted/0/983630879.md
    data/1/985127708.pdf  →  extracted/1/985127708.md
"""

import os

# CPU-Thread-Beschränkung – muss VOR allen anderen Imports gesetzt werden,
# damit NumPy, PyTorch, OpenBLAS etc. diese Werte beim Laden übernehmen.
# THREAD_ENV = {
#     "OMP_NUM_THREADS":          "1",
#     "MKL_NUM_THREADS":          "1",
#     "OPENBLAS_NUM_THREADS":     "1",
#     "NUMEXPR_NUM_THREADS":      "1",
#     "VECLIB_MAXIMUM_THREADS":   "1",
#     "BLIS_NUM_THREADS":         "1",
#     "RAYON_NUM_THREADS":        "1",
#     "GOTO_NUM_THREADS":         "1",
#     "TF_NUM_INTEROP_THREADS":   "1",
#     "TF_NUM_INTRAOP_THREADS":   "1",
#     "TOKENIZERS_PARALLELISM":   "false",
# }
# os.environ.update(THREAD_ENV)

import argparse
import json
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import FIRST_COMPLETED, wait
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════════
#  KONFIGURATION  – hier anpassen oder per CLI-Argument übergeben
# ═══════════════════════════════════════════════════════════════════
INPUT_DIR    = Path("data")                 # Basis-Ordner mit Unterordnern 0–9, X
OUTPUT_DIR   = Path("Docling_Extraction")  # Ausgabe (Struktur aus data/ wird gespiegelt)
STATE_FILE   = Path("extraction_state.json")
LOG_FILE     = Path("extraction.log")
DOCLING_CMD  = "docling"          # Docling-Befehl (oder absoluter Pfad)
WORKERS      = 1                  # parallele Threads
ALLOWED_CORES = list(range(0, 2)) # CPU-Kerne die genutzt werden dürfen (z.B. range(10,20))
MIN_CHARS    = 200                # weniger Zeichen → VLM-Fallback
VLM_FALLBACK = False              # VLM-Fallback aktivieren?
SAVE_EVERY   = 1                  # State nach JEDER PDF speichern → sicherer Neustart
DOCLING_API_URL = "http://localhost:8080/documents/convert"  # URL der KISSKI-Docling-API
# DOCLING_API_URL = "https://chat-ai.academiccloud.de/v1/documents/convert"
DOCLING_CLIENT = "api"           # 'api' oder 'local' fuer Standard-Pipeline
DOCLING_API_MODE = "sync"        # 'sync' -> /documents/convert, 'async' -> /conversion-jobs
API_POLL_INTERVAL = 1.0           # Sekunden zwischen Status-Checks im API-Async-Modus
API_TIMEOUT_SECONDS = 1800        # Maximale Laufzeit fuer einen API-Job
DOCLING_SUBPROCESS_TIMEOUT = 1800 # Maximale Laufzeit fuer den lokalen docling-Subprocess

# ── Vorabklassifikation (PyMuPDF, optional) ───────────────────────
# Bevor die Standard-Pipeline überhaupt läuft, wird die PDF-Struktur
# geprüft: reine Scans (kaum Text, aber Bilder) und PDFs mit Fonts
# ohne ToUnicode-Mapping (klassische Ursache für CID-Garbage-Text)
# gehen bei aktiviertem VLM-Fallback direkt zu VLM – das spart einen
# von vornherein aussichtslosen Standard-Pipeline-Durchlauf.
# Ist PyMuPDF nicht installiert, wird dieser Schritt übersprungen und
# die Standard-Pipeline läuft wie gehabt für jede PDF.
ENABLE_PRECLASSIFY       = True
CID_FONT_RATIO_MAX       = 0.5   # > 50 % Fonts ohne ToUnicode → cid_risk

# ── Garbage-Erkennung: 5 Qualitätsmetriken ────────────────────────
# Jede Metrik hat einen Threshold – wird einer verletzt → VLM-Fallback.
#
#  0. cid_escape_ratio      Anteil CID-Escape-Artefakte im Text
#                           ( (cid:123), /C45, /g12 ... ). Entsteht, wenn
#                           eingebettete Fonts kein ToUnicode-Mapping haben
#                           und der Extraktor die rohen Glyph-IDs ausgibt.
CID_ESCAPE_RATIO_MAX    = 0.30   # > 30 %  → VLM

#  1. alphabetic_ratio      Anteil echter Buchstaben im Text
#                           Garbage-Text: voll von /x45, ■, ❙ usw. → niedriger Wert
ALPHABETIC_RATIO_MIN    = 0.50   # < 50 %  → VLM

#  2. unicode_anomaly_ratio Anteil von Zeichen AUSSERHALB normaler
#                           Unicode-Bereiche (Basic Latin, Latin Extended,
#                           gängige Satzzeichen, Währungen)
#                           Encoding-Müll liegt fast immer in Private-Use-
#                           oder sehr hohen Codepoint-Bereichen
UNICODE_ANOMALY_MAX     = 0.08   # >  8 %  → VLM

#  3. dictionary_coverage   Anteil wortartiger Tokens (nur Buchstaben,
#                           Länge 2–25) von allen Whitespace-Tokens.
#                           Garbage: /x45/D2/CV → kaum echte Wörter
DICTIONARY_COVERAGE_MIN = 0.40   # < 40 %  → VLM

#  4. language_confidence   Konfidenz der Spracherkennung (langdetect).
#                           Garbage ist keine erkennbare Sprache → niedrige Konfidenz.
#                           Wird übersprungen wenn langdetect nicht installiert ist.
LANGUAGE_CONFIDENCE_MIN = 0.70   # < 70 %  → VLM
# ═══════════════════════════════════════════════════════════════════

_log_lock   = threading.Lock()
_state_lock = threading.Lock()

# CID-Escape-Artefakte: "(cid:123)" (pdfminer/pdftotext-Stil) sowie
# "/C45", "/g12", "/i255" (Font-Subset-Glyphnamen-Stil aus dem
# Docling-Issue #2963 – https://github.com/docling-project/docling/issues/2963)
_CID_TOKEN_RE = re.compile(r'^\(cid:\d+\)$|^/[A-Za-z]{0,3}\d{1,4}$')


def set_cpu_affinity():
    """
    Beschränkt den Prozess auf ALLOWED_CORES.
    Versucht zuerst os.sched_setaffinity (Linux), dann psutil als Fallback.
    """
    try:
        os.sched_setaffinity(0, ALLOWED_CORES)
        return True
    except Exception:
        try:
            import psutil
            psutil.Process().cpu_affinity(ALLOWED_CORES)
            return True
        except Exception:
            return False


# ── Hilfsfunktionen ────────────────────────────────────────────────

def log(msg):
    """Gibt eine Zeile mit Zeitstempel aus (tqdm-kompatibel) und schreibt ins Log."""
    line = f"{datetime.now():%H:%M:%S}  {msg}"
    tqdm.write(line)
    with _log_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def load_state():
    """Lädt den Fortschritt aus extraction_state.json."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_state(state):
    """Speichert den Fortschritt atomar (kein korruptes JSON bei Absturz)."""
    with _state_lock:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STATE_FILE)


def out_path(pdf_path):
    """Berechnet den Ausgabepfad – spiegelt die Unterordner-Struktur.
    data/0/983630879.pdf      →  Docling_Extraction/0/983630879.md   (Unterordner-Modus)
    hybride_pdfs/983630879.pdf →  Docling_Extraction/983630879.md    (Flach-Modus)
    """
    rel = pdf_path.relative_to(INPUT_DIR)
    return OUTPUT_DIR / rel.parent / f"{pdf_path.stem}.md"


def cid_escape_ratio(text):
    """
    Anteil CID-Escape-Artefakte an allen Whitespace-Tokens.
    Typisches Symptom fehlender ToUnicode-Mappings bei Subset-Fonts:
    der Extraktor gibt rohe Glyph-/CID-Codes statt lesbarer Zeichen aus,
    z.B. "/31 /8 /18 /12 /i255 ..." oder "(cid:97)(cid:98)...".
    """
    tokens = text.split()
    if not tokens:
        return 0.0
    cid_like = sum(1 for t in tokens if _CID_TOKEN_RE.match(t))
    return cid_like / len(tokens)


def is_garbage(text):
    """
    Prüft Textqualität anhand von 5 sprachunabhängigen Metriken.
    Gibt (is_garbage: bool, reason: str) zurück.

    Metriken:
      0. cid_escape_ratio     – Anteil CID-/Glyph-Escape-Artefakte
      1. alphabetic_ratio     – Anteil echter Buchstaben
      2. unicode_anomaly_ratio – Anteil ungewöhnlicher Unicode-Zeichen
      3. dictionary_coverage  – Anteil wortartiger Tokens
      4. language_confidence  – Spracherkennungs-Konfidenz (langdetect, optional)
    """
    if not text or not text.strip():
        return True, "leer"

    # ── Metrik 0: cid_escape_ratio (billigste Prüfung zuerst) ─────
    cid_ratio = cid_escape_ratio(text)
    if cid_ratio > CID_ESCAPE_RATIO_MAX:
        return True, f"cid_escape_ratio={cid_ratio:.2f} > {CID_ESCAPE_RATIO_MAX}"

    # ── Metrik 1: alphabetic_ratio ────────────────────────────────
    total = len(text)
    alpha = sum(1 for c in text if c.isalpha())
    alphabetic_ratio = alpha / total
    if alphabetic_ratio < ALPHABETIC_RATIO_MIN:
        return True, f"alphabetic_ratio={alphabetic_ratio:.2f} < {ALPHABETIC_RATIO_MIN}"

    # ── Metrik 2: unicode_anomaly_ratio ───────────────────────────
    # "Normal" = Basic Latin, Latin-1 Supplement, Latin Extended A/B,
    #            gängige Satzzeichen (U+2000–U+206F), Whitespace
    # Alles andere (Private Use, hohe Codepoints, Encoding-Müll) → anomal
    def is_anomaly(c):
        cp = ord(c)
        return not (
            0x0020 <= cp <= 0x024F or   # Basic Latin + Latin Extended A/B
            0x2000 <= cp <= 0x206F or   # General Punctuation
            0x20A0 <= cp <= 0x20CF or   # Currency Symbols
            cp in (0x0009, 0x000A, 0x000D)  # Tab, LF, CR
        )
    anomalies = sum(1 for c in text if is_anomaly(c))
    unicode_anomaly_ratio = anomalies / total
    if unicode_anomaly_ratio > UNICODE_ANOMALY_MAX:
        return True, f"unicode_anomaly_ratio={unicode_anomaly_ratio:.2f} > {UNICODE_ANOMALY_MAX}"

    # ── Metrik 3: dictionary_coverage ────────────────────────────
    tokens = text.split()
    if tokens:
        word_tokens = [t for t in tokens if re.fullmatch(r'[^\W\d_]{2,25}', t)]
        dictionary_coverage = len(word_tokens) / len(tokens)
        if dictionary_coverage < DICTIONARY_COVERAGE_MIN:
            return True, f"dictionary_coverage={dictionary_coverage:.2f} < {DICTIONARY_COVERAGE_MIN}"

    # ── Metrik 4: language_confidence (optional) ─────────────────
    try:
        from langdetect import detect_langs
        sample = text[:5000]
        langs  = detect_langs(sample)
        confidence = langs[0].prob if langs else 0.0
        if confidence < LANGUAGE_CONFIDENCE_MIN:
            return True, f"language_confidence={confidence:.2f} < {LANGUAGE_CONFIDENCE_MIN}"
    except Exception:
        pass  # langdetect nicht installiert → überspringen

    return False, ""


# ── Vorabklassifikation der PDF-Struktur (vor der Extraktion) ─────

def classify_pdf(pdf_path):
    """
    Schnelle, strukturelle Vorabklassifikation mit PyMuPDF – noch OHNE
    Docling aufzurufen. Unterscheidet:

      "scan"      kaum/kein Text-Layer, aber Bilder vorhanden
                  → praktisch sicher ein gescanntes Dokument
      "cid_risk"  Text-Layer vorhanden, aber ein grosser Teil der
                  eingebetteten Fonts hat kein ToUnicode-Mapping
                  → Standard-Extraktion droht CID-/Glyph-Garbage zu liefern
      "digital"   normaler born-digital Text-Layer

    Ist PyMuPDF nicht installiert oder schlägt die Analyse fehl, wird
    konservativ "digital" zurückgegeben – die Standard-Pipeline läuft
    dann wie zuvor unverändert für jede PDF.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return "digital"

    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return "digital"

    try:
        visible_chars = 0
        image_count = 0
        fonts_total = 0
        fonts_without_tounicode = 0

        for page in doc:
            visible_chars += len(page.get_text("text"))
            image_count += len(page.get_images(full=True))
            for font in page.get_fonts(full=True):
                fonts_total += 1
                try:
                    font_obj = doc.xref_object(font[0])
                except Exception:
                    continue
                if "ToUnicode" not in font_obj:
                    fonts_without_tounicode += 1

        if visible_chars < MIN_CHARS and image_count > 0:
            return "scan"

        if fonts_total > 0 and (fonts_without_tounicode / fonts_total) > CID_FONT_RATIO_MAX:
            return "cid_risk"

        return "digital"
    except Exception:
        return "digital"
    finally:
        doc.close()


# ── Docling-Aufruf ─────────────────────────────────────────────────

def run_docling(pdf_path, pipeline="standard"):
    """Ruft Docling als Subprocess auf. Gibt (ok: bool, text: str) zurück."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [DOCLING_CMD, "--to", "md", "--output", tmp]
        if pipeline == "vlm":
            cmd += ["--pipeline", "vlm"]
        cmd.append(str(pdf_path))

        try:
            r = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=DOCLING_SUBPROCESS_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return False, f"Timeout nach {DOCLING_SUBPROCESS_TIMEOUT}s"
        except FileNotFoundError:
            return False, f"'{DOCLING_CMD}' nicht gefunden – Conda-Umgebung aktiv?"
        except Exception as e:
            return False, str(e)

        if r.returncode != 0:
            return False, r.stderr.strip()[:300]

        md_files = list(Path(tmp).glob("*.md"))
        if not md_files:
            return False, "Keine .md-Datei erzeugt"

        return True, md_files[0].read_text(encoding="utf-8")


def run_docling_from_api(pdf_path):
    """Ruft die externe KISSKI-Docling-API auf. Gibt (ok: bool, text: str) zurück."""
    api_key = (os.getenv("KISSKI_API_KEY") or "").strip()

    try:
        file_bytes = pdf_path.read_bytes()
    except Exception as e:
        return False, f"PDF konnte nicht gelesen werden: {e}"

    boundary = f"----kisski-boundary-{uuid.uuid4().hex}"
    body = b"".join([
        f"--{boundary}\r\n".encode("utf-8"),
        (
            f'Content-Disposition: form-data; name="document"; '
            f'filename="{pdf_path.name}"\r\n'
        ).encode("utf-8"),
        b"Content-Type: application/pdf\r\n\r\n",
        file_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ])

    headers = {
        "accept": "application/json",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        DOCLING_API_URL,
        data=body,
        method="POST",
        headers=headers,
    )

    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            response_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
        return False, f"HTTP {e.code}: {(err_body or str(e.reason))[:300]}"
    except urllib.error.URLError as e:
        return False, f"API nicht erreichbar: {e.reason}"
    except Exception as e:
        return False, str(e)

    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError:
        return False, "API-Antwort ist kein gueltiges JSON"

    markdown = payload.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return False, "API-Antwort enthaelt kein markdown-Feld"

    return True, markdown


def _build_api_multipart_body(pdf_path):
    """Baut den multipart/form-data Body fuer den Upload einer PDF."""
    try:
        file_bytes = pdf_path.read_bytes()
    except Exception as e:
        return None, None, f"PDF konnte nicht gelesen werden: {e}"

    boundary = f"----kisski-boundary-{uuid.uuid4().hex}"
    body = b"".join([
        f"--{boundary}\r\n".encode("utf-8"),
        (
            f'Content-Disposition: form-data; name="document"; '
            f'filename="{pdf_path.name}"\r\n'
        ).encode("utf-8"),
        b"Content-Type: application/pdf\r\n\r\n",
        file_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ])
    return boundary, body, None


def _derive_conversion_jobs_url(base_url):
    """Leitet aus /documents/convert die asynchrone /conversion-jobs URL ab."""
    clean_url = base_url.rstrip("/")
    if clean_url.endswith("/documents/convert"):
        return clean_url[: -len("/documents/convert")] + "/conversion-jobs"
    return clean_url


def run_docling_from_api_async(pdf_path):
    """Nutzt die Async-API (Celery): Job anlegen, pollen, Markdown holen."""
    api_key = (os.getenv("KISSKI_API_KEY") or "").strip()
    jobs_url = _derive_conversion_jobs_url(DOCLING_API_URL)

    boundary, body, err = _build_api_multipart_body(pdf_path)
    if err:
        return False, err

    submit_headers = {
        "accept": "application/json",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    if api_key:
        submit_headers["Authorization"] = f"Bearer {api_key}"

    submit_req = urllib.request.Request(
        jobs_url,
        data=body,
        method="POST",
        headers=submit_headers,
    )

    try:
        with urllib.request.urlopen(submit_req, timeout=60) as resp:
            submit_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
        return False, f"HTTP {e.code}: {(err_body or str(e.reason))[:300]}"
    except urllib.error.URLError as e:
        return False, f"API nicht erreichbar: {e.reason}"
    except Exception as e:
        return False, str(e)

    try:
        submit_payload = json.loads(submit_text)
    except json.JSONDecodeError:
        return False, "API-Antwort ist kein gueltiges JSON (Job-Erstellung)"

    job_id = submit_payload.get("job_id")
    if not job_id:
        return False, "API-Antwort enthaelt kein job_id"

    log(f"↗ API-Job  {pdf_path.name}  job_id={job_id}")

    status_url = f"{jobs_url.rstrip('/')}/{urllib.parse.quote(str(job_id), safe='')}"
    status_headers = {"accept": "application/json"}
    if api_key:
        status_headers["Authorization"] = f"Bearer {api_key}"

    deadline = time.monotonic() + API_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status_req = urllib.request.Request(
            status_url,
            method="GET",
            headers=status_headers,
        )
        try:
            with urllib.request.urlopen(status_req, timeout=30) as resp:
                status_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            return False, f"HTTP {e.code} (Status): {(err_body or str(e.reason))[:300]}"
        except urllib.error.URLError as e:
            return False, f"Status-API nicht erreichbar: {e.reason}"
        except Exception as e:
            return False, str(e)

        try:
            status_payload = json.loads(status_text)
        except json.JSONDecodeError:
            return False, "API-Antwort ist kein gueltiges JSON (Status)"

        status = status_payload.get("status")
        if status == "SUCCESS":
            result = status_payload.get("result") or {}
            markdown = result.get("markdown") if isinstance(result, dict) else None
            if not isinstance(markdown, str) or not markdown.strip():
                return False, "Job erfolgreich, aber kein markdown in result"
            return True, markdown

        if status == "IN_PROGRESS":
            time.sleep(API_POLL_INTERVAL)
            continue

        error = status_payload.get("error")
        return False, f"Job fehlgeschlagen ({status}): {str(error)[:200]}"

    return False, f"Timeout nach {API_TIMEOUT_SECONDS}s beim Warten auf Job {job_id}"


# ── Verarbeitung einer einzelnen PDF ───────────────────────────────

def process_one(pdf_path):
    """
    Extrahiert eine PDF mit Standard-Pipeline, bei Misserfolg mit VLM-Fallback.
    Gibt (dateiname, status) zurück.
    Status: 'success' | 'vlm_success' | 'failed'

    Vor der Standard-Pipeline wird die PDF-Struktur klassifiziert
    (classify_pdf): erkannte Scans oder Fonts ohne ToUnicode-Mapping
    ("cid_risk") gehen bei aktiviertem VLM-Fallback direkt zu VLM, ohne
    den von vornherein aussichtslosen Standard-Durchlauf zu verschwenden.
    """
    target = out_path(pdf_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    pdf_type = classify_pdf(pdf_path) if ENABLE_PRECLASSIFY else "digital"
    skip_standard = pdf_type in ("scan", "cid_risk") and VLM_FALLBACK

    ok, text, garbage, garbage_reason = False, "", False, ""

    if not skip_standard:
        # 1. Standard-Pipeline (Client per CLI: api/local)
        if DOCLING_CLIENT == "api":
            if DOCLING_API_MODE == "async":
                ok, text = run_docling_from_api_async(pdf_path)
            else:
                ok, text = run_docling_from_api(pdf_path)
        else:
            ok, text = run_docling(pdf_path, pipeline="standard")
        garbage, garbage_reason = is_garbage(text) if (ok and text) else (False, "")
        if ok and len(text) >= MIN_CHARS and not garbage:
            target.write_text(text, encoding="utf-8")
            log(f"✓  {pdf_path.name}  ({len(text):,} Zeichen)")
            return pdf_path.name, "success"
    else:
        log(f"→ VLM (Vorabklassifikation: {pdf_type})  {pdf_path.name}")

    # 2. VLM-Fallback
    if VLM_FALLBACK:
        if skip_standard:
            reason = f"Vorabklassifikation: {pdf_type}"
        elif not ok:
            reason = text[:120]
        elif len(text) < MIN_CHARS:
            reason = f"{len(text)} Zeichen (zu wenig)"
        else:
            reason = garbage_reason  # z.B. "alphabetic_ratio=0.12 < 0.5"
        if not skip_standard:
            log(f"→ VLM  {pdf_path.name}  [{reason}]")

        ok_v, text_v = run_docling(pdf_path, pipeline="vlm")
        if ok_v and text_v.strip():
            target.write_text(text_v, encoding="utf-8")
            log(f"✓ VLM  {pdf_path.name}  ({len(text_v):,} Zeichen)")
            return pdf_path.name, "vlm_success"

        log(f"✗ VLM  {pdf_path.name}  {text_v[:120]}")
    else:
        if not ok:
            reason = text[:120]
        elif len(text) < MIN_CHARS:
            reason = "(zu kurz)"
        elif garbage:
            reason = garbage_reason
        else:
            reason = "(unbekannt)"
        log(f"✗  {pdf_path.name}  {reason}")

    return pdf_path.name, "failed"


# ── Hauptprogramm ──────────────────────────────────────────────────

def main():
    global INPUT_DIR, OUTPUT_DIR, VLM_FALLBACK, DOCLING_CLIENT, DOCLING_API_MODE

    parser = argparse.ArgumentParser(description="Docling Bulk-Extraktion")
    parser.add_argument("--input-dir",    type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir",   type=Path, default=OUTPUT_DIR)
    parser.add_argument("--workers",      type=int,  default=WORKERS)
    parser.add_argument("--retry-failed", action="store_true",
                        help="Fehlgeschlagene PDFs erneut versuchen")
    vlm_group = parser.add_mutually_exclusive_group()
    vlm_group.add_argument("--vlm", dest="vlm_fallback", action="store_true",
                           help="VLM-Fallback aktivieren")
    vlm_group.add_argument("--no-vlm", dest="vlm_fallback", action="store_false",
                           help="VLM-Fallback deaktivieren")
    parser.set_defaults(vlm_fallback=VLM_FALLBACK)
    parser.add_argument("--client", choices=["api", "local"], default=DOCLING_CLIENT,
                        help="Standard-Extraktionsclient: 'api' (KISSKI) oder 'local' (docling)")
    parser.add_argument("--api-mode", choices=["sync", "async"], default=DOCLING_API_MODE,
                        help="Nur bei --client api: 'sync' fuer /documents/convert, 'async' fuer /conversion-jobs")
    args = parser.parse_args()

    INPUT_DIR    = args.input_dir
    OUTPUT_DIR   = args.output_dir
    VLM_FALLBACK = args.vlm_fallback
    DOCLING_CLIENT = args.client
    DOCLING_API_MODE = args.api_mode

    # CPU-Kerne beschränken
    if set_cpu_affinity():
        print(f"  CPU-Kerne: {ALLOWED_CORES}")
    else:
        print("  CPU-Affinität konnte nicht gesetzt werden (kein Linux oder psutil fehlt)")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # PDFs sammeln: entweder aus Unterordnern (data/0/, data/1/, ...)
    # oder direkt im Ordner (hybride_pdfs/*.pdf) – beides funktioniert!
    subfolders = sorted([d for d in INPUT_DIR.iterdir() if d.is_dir()])
    pdfs_flat  = sorted(INPUT_DIR.glob("*.pdf"))

    if subfolders:
        mode = "subfolders"
        print(f"  Modus: Unterordner ({len(subfolders)} Ordner: {[d.name for d in subfolders]})")
    elif pdfs_flat:
        mode = "flat"
        print(f"  Modus: Flach ({len(pdfs_flat)} PDFs direkt in '{INPUT_DIR}')")
    else:
        print(f"Keine PDFs in '{INPUT_DIR}' gefunden!")
        sys.exit(1)

    # Gesamtzahl PDFs für die Übersicht
    all_pdfs = [p for d in subfolders for p in sorted(d.glob("*.pdf"))] if mode == "subfolders" else pdfs_flat

    print(f"\n{'═'*55}")
    print(f"  DOCLING BULK-EXTRAKTION")
    print(f"  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Input:    {INPUT_DIR.resolve()}")
    print(f"  Output:   {OUTPUT_DIR.resolve()}")
    print(f"  PDFs:     {len(all_pdfs):,}")
    print(f"  Workers:  {args.workers}")
    print(f"  Client:   {DOCLING_CLIENT}")
    if DOCLING_CLIENT == "api":
        print(f"  API-Modus:{DOCLING_API_MODE}")
    print(f"  VLM:      {'JA' if VLM_FALLBACK else 'NEIN'}")
    print(f"{'═'*55}\n")

    # State laden – bereits fertige PDFs überspringen
    state = load_state()
    skip  = {"success", "vlm_success"}
    if not args.retry_failed:
        skip.add("failed")

    n_skipped_total = sum(1 for p in all_pdfs if state.get(p.name) in skip)
    print(f"Übersprungen (bereits fertig): {n_skipped_total:,}")
    print(f"Zu verarbeiten:                {len(all_pdfs) - n_skipped_total:,}\n")

    counts      = {"success": 0, "vlm_success": 0, "failed": 0}
    n_processed = 0

    # ── Strg+C abfangen → sofort stoppen, Status ausgeben ─────────
    stop_event = threading.Event()
    interrupted = False
    interrupt_snapshot = {"running": 0, "waiting": 0, "cancelled": 0}

    def _on_sigint(sig, frame):
        if not stop_event.is_set():
            tqdm.write("\n[!] Strg+C erkannt – stoppe sofort und erfasse Zwischenstand …")
            stop_event.set()

    signal.signal(signal.SIGINT,  _on_sigint)
    signal.signal(signal.SIGTERM, _on_sigint)

    # ── Ordner nacheinander abarbeiten ────────────────────────────
    folder_list = subfolders if mode == "subfolders" else [INPUT_DIR]

    for folder in tqdm(folder_list, desc="Ordner", unit="ordner",
                       dynamic_ncols=True, position=0):

        if stop_event.is_set():
            break

        folder_pdfs = sorted(folder.glob("*.pdf"))
        todo        = [p for p in folder_pdfs if state.get(p.name) not in skip]

        tqdm.write(f"\n── Ordner {folder.name}: {len(folder_pdfs)} PDFs, "
                   f"davon {len(todo)} zu verarbeiten ──")

        if not todo:
            tqdm.write(f"   Ordner {folder.name} bereits vollständig – übersprungen.")
            continue

        # Innerer Fortschrittsbalken pro Ordner
        with tqdm(total=len(todo), unit="pdf",
                  desc=f"  [{folder.name}] ✓0 ✗0",
                  dynamic_ncols=True, position=1, leave=True) as bar:

            def _handle(name, status):
                nonlocal n_processed
                state[name] = status
                counts[status] = counts.get(status, 0) + 1
                n_processed += 1
                if n_processed % SAVE_EVERY == 0:
                    save_state(state)
                bar.update(1)
                ok_n = counts["success"] + counts["vlm_success"]
                bar.set_description(f"  [{folder.name}] ✓{ok_n} ✗{counts['failed']}")

            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(process_one, p): p for p in todo}
                pending = set(futures)

                while pending:
                    if stop_event.is_set():
                        interrupted = True

                        # Bereits fertige Jobs noch ohne Blockieren verarbeiten.
                        done_now = {f for f in pending if f.done()}
                        for fut in done_now:
                            pending.remove(fut)
                            pdf_path = futures[fut]
                            try:
                                name, status = fut.result()
                            except Exception as e:
                                name, status = pdf_path.name, "failed"
                                log(f"✗ CRASH  {pdf_path.name}  {e}")
                            _handle(name, status)

                        cancelled_now = 0
                        for fut in list(pending):
                            if fut.cancel():
                                cancelled_now += 1

                        interrupt_snapshot["running"] += sum(1 for f in pending if f.running())
                        interrupt_snapshot["waiting"] += sum(
                            1 for f in pending if (not f.running() and not f.done())
                        )
                        interrupt_snapshot["cancelled"] += cancelled_now

                        executor.shutdown(wait=False, cancel_futures=True)
                        break

                    done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    for fut in done:
                        pdf_path = futures[fut]
                        try:
                            name, status = fut.result()
                        except Exception as e:
                            name, status = pdf_path.name, "failed"
                            log(f"✗ CRASH  {pdf_path.name}  {e}")
                        _handle(name, status)

            if stop_event.is_set():
                break

        tqdm.write(f"── Ordner {folder.name} fertig ──")

    # Finalen State speichern
    save_state(state)

    if interrupted:
        print(f"\n{'═'*55}")
        print(f"  ABGEBROCHEN  {datetime.now():%H:%M:%S}")
        print(f"  Bereits verarbeitet: {n_processed:>6,}")
        print(f"  ✓ Standard-Pipeline: {counts['success']:>6,}")
        print(f"  ✓ VLM-Fallback:      {counts['vlm_success']:>6,}")
        print(f"  ✗ Fehlgeschlagen:    {counts['failed']:>6,}")
        print(f"  Laufend beim Abbruch: {interrupt_snapshot['running']:>5,}")
        print(f"  Wartend beim Abbruch: {interrupt_snapshot['waiting']:>5,}")
        print(f"  Abgebrochen (cancel): {interrupt_snapshot['cancelled']:>5,}")
        print(f"  State gespeichert in: {STATE_FILE.resolve()}")
        print(f"{'═'*55}\n")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130)

    # Abschlussbericht
    print(f"\n{'═'*55}")
    print(f"  FERTIG  {datetime.now():%H:%M:%S}")
    print(f"  ✓ Standard-Pipeline:  {counts['success']:>6,}")
    print(f"  ✓ VLM-Fallback:       {counts['vlm_success']:>6,}")
    print(f"  ✗ Fehlgeschlagen:     {counts['failed']:>6,}")
    print(f"  Output:  {OUTPUT_DIR.resolve()}")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()
