CMD = index

RESET = \033[0m
BOLD = \033[1m
GREEN = \033[32m
YELLOW = \033[33m
CYAN = \033[36m
RED = \033[31m

run:
	@clear
	@printf "$(CYAN)$(BOLD)Running: $(CMD)$(RESET)\n"
	@uv run -m src $(CMD)

install:
	@clear
	@printf "$(YELLOW)$(BOLD)Installing required tools to run the project...$(RESET)\n"
	@uv sync
	@printf "$(GREEN)$(BOLD)Installation completed$(RESET)\n"

debug:
	@clear
	@printf "$(YELLOW)$(BOLD)Starting debugger...$(RESET)\n"
	@uv run -m pdb src

clean:
	@clear
	@printf "$(RED)$(BOLD)Cleaning caches...$(RESET)\n"
	@rm -rf __pycache__ .mypy_cache ./src/__pycache__ ./src/.mypy_cache
	@printf "$(GREEN)$(BOLD)Clean is done$(RESET)\n"

lint:
	@clear
	@printf "$(CYAN)$(BOLD)Running flake8 + mypy checks...$(RESET)\n"
	@uv run flake8 src
	@uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
	@printf "$(GREEN)$(BOLD)Lint passed$(RESET)\n"

lint-strict:
	@clear
	@printf "$(CYAN)$(BOLD)Running strict lint...$(RESET)\n"
	@uv run flake8 src
	@uv run mypy src --strict
	@printf "$(GREEN)$(BOLD)Strict lint passed$(RESET)\n"

index:
	@clear
	@printf "$(CYAN)$(BOLD)Running: Indexing$(RESET)\n"
	@uv run -m src index

search:
	@clear
	@printf "$(CYAN)$(BOLD)Running: Search$(RESET)\n"
	@uv run -m src search

search_docs:
	@clear
	@printf "$(CYAN)$(BOLD)Running: Search_Dataset for Docs$(RESET)\n"
	@uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions

search_code:
	@clear
	@printf "$(CYAN)$(BOLD)Running: Search_Dataset for Code$(RESET)\n"
	@uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions

evaluate_docs:
	@printf "$(CYAN)$(BOLD)Running: Evaluate for Docs$(RESET)\n"
	@./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets/AnsweredQuestions/dataset_docs_public.json --k 10 --max_context_length 2000

evaluate_code:
	@printf "$(CYAN)$(BOLD)Running: Evaluate for Code$(RESET)\n"
	@./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets/AnsweredQuestions/dataset_code_public.json --k 10 --max_context_length 2000

evaluate: evaluate_docs evaluate_code

.PHONY: install run debug clean lint lint-strict index search search_docs search_code evaluate_docs evaluate_code evaluate

