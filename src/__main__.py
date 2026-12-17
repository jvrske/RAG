import fire
import json
from pydantic import ValidationError
from pathlib import Path
from tqdm import tqdm
from src import indexer
from src.models import MinimalSearchResults, RagDataset, StudentSearchResults
from src.models import MinimalAnswer, StudentSearchResultsAndAnswer
from src.retriever import search as search_chunks
from src.evaluation import recall_at_k


def index(max_chunk_size: int = 2000) -> None:
    """Build the search index over data/raw/ and persist it."""

    if invalid_int("chunk size", max_chunk_size):
        return

    if max_chunk_size < 1:
        print(f"Error: chunk size must be a valid "
              f"number (received {max_chunk_size})")
        return

    if max_chunk_size > 2000:
        print(f"Error: chunk size can't be greater than "
              f"2000 (received {max_chunk_size})")
        return

    chunks, retriever = indexer.build(max_chunk_size)
    indexer.save(chunks, retriever)
    print(f"Indexed {len(chunks)} chunks into {indexer.PROCESSED_DIR}")


def search(query: str, k: int = 10) -> None:
    """Print the top-k sources for a single query."""

    if invalid_int("k", k):
        return

    if k < 1:
        print(f"Error: k must have at least 1 (received {k})")
        return

    query = str(query).strip()
    if not query:
        print("Error: query is empty")
        return

    try:
        chunks, retriever_index = indexer.load()
    except (FileNotFoundError, json.JSONDecodeError) as error:
        print(f"Error: {error}")
        return

    sources = search_chunks(query, k, chunks, retriever_index)
    if not sources:
        print("No relevant sources found")
        return
    for rank, source in enumerate(sources, 1):
        print(f"{rank}. {source.file_path} "
              f"[{source.first_character_index}, "
              f"{source.last_character_index}]")


def search_dataset(dataset_path: str, save_directory: str,
                   k: int = 10) -> None:
    """Search every question of a dataset and write the results as JSON."""

    if invalid_int("k", k):
        return

    if k < 1:
        print(f"Error: k must have at least 1 (received {k})")
        return

    try:
        with open(dataset_path, encoding="utf-8") as f:
            dataset = RagDataset(**json.load(f))
        chunks, retriever = indexer.load()
    except (FileNotFoundError, json.JSONDecodeError,
            ValidationError) as error:
        print(f"Error: {error}")
        return

    results = []
    for question in tqdm(dataset.rag_questions, desc="searching"):
        sources = search_chunks(question.question, k, chunks, retriever)
        results.append(MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
        ))

    student = StudentSearchResults(k=k, search_results=results)

    directory = Path(save_directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(dataset_path).stem
    parent = Path(dataset_path).parent.name
    output_path = directory / f"{parent}_{stem}_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(student.model_dump(), f, indent=2)

    print(f"Wrote {len(student.search_results)} results "
          f"(k={student.k}) to {output_path}")


def answer(query: str, k: int = 10) -> None:
    """Answer a single query from the sources retrieved for it."""

    if invalid_int("k", k):
        return

    if k < 1:
        print(f"Error: k must have at least 1 (received {k})")
        return

    query = str(query).strip()
    if not query:
        print("Error: query is empty")
        return

    from src import generator

    try:
        chunks, retriever = indexer.load()
    except (FileNotFoundError, json.JSONDecodeError) as error:
        print(f"Error: {error}")
        return

    sources = search_chunks(query, k, chunks, retriever)
    response = generator.generate(query, sources)

    print(f"{response}\n")
    for n, source in enumerate(sources, 1):
        print(f"[{n}] {source.file_path} "
              f"[{source.first_character_index}, "
              f"{source.last_character_index}]")


def answer_dataset(student_search_results_path: str,
                   save_directory: str) -> None:
    """Generate an answer for every question of a search-results file."""

    try:
        with open(student_search_results_path, encoding="utf-8") as f:
            student = StudentSearchResults(**json.load(f))
    except (FileNotFoundError, json.JSONDecodeError, ValidationError) as e:
        print(f"Error: {e}")
        return

    from src import generator

    answers = []

    for item in tqdm(student.search_results, desc="answering"):
        response = generator.generate(item.question, item.retrieved_sources)
        answers.append(MinimalAnswer(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=item.retrieved_sources,
            answer=response,
        ))

    student_answers = StudentSearchResultsAndAnswer(
        k=student.k, search_results=answers)

    directory = Path(save_directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(student_search_results_path).stem
    output_path = directory / f"{stem}_answers.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(student_answers.model_dump(), f, indent=2)

    print(f"Wrote {len(answers)} answers to {output_path}")


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    """Report our own recall@k against a ground-truth dataset."""

    try:
        with open(student_search_results_path, encoding="utf-8") as f:
            student = StudentSearchResults(**json.load(f))

        with open(dataset_path, encoding="utf-8") as f:
            data_set = RagDataset(**json.load(f))

    except (FileNotFoundError, json.JSONDecodeError, ValidationError) as e:
        print(f"Error: {e}")
        return

    try:
        recall = recall_at_k(student, data_set)
    except ValueError as e:
        print(f"Error: {e}")
        return

    print(f"recall@{student.k} = {recall:.4f}")


def invalid_int(name: str, value: object) -> bool:
    """Print an error and tell the caller to stop when value is not an int.

    Fire ignores type hints: it hands over whatever the shell gave it,
    so an argument annotated int can arrive as a string or a float and
    only fail several calls deeper.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        print(f"Error: {name} must be an integer (received {value!r})")
        return True
    return False


fire.Fire({"index": index, "search": search,
           "search_dataset": search_dataset, "answer": answer,
           "answer_dataset": answer_dataset, "evaluate": evaluate})
