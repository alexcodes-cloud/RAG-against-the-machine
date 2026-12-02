*This project has been created as part of the 42 curriculum by yel-azim*

# Description:

## RAG-against-the-machine:
A model only “knows” what it was trained on, and retraining it to add knowledge is slow and costly. RAG takes another route: instead of putting knowledge into the model, you give it access to an external source of your choosing and let it pull from there at answer time

# Instructions:

## Installation:
make install

- The previous command is responsible of installing the necessary packages required to run the project using uv

## Running:
uv run -m src

- The command is responsible for showing the available methods to use for example:
  - ```index```: which is used to index the available files inside the directory named ```./data/raw/vllm-0.10.1/*``` and save the chunking result inside two pkl files one for the ```./data/processed/bm25.pkl``` and the other one ```./data/processed/chunks.pkl```
  - ```answer```: which is used to answer a question from the user query *uv run -m src answer "What is docker?"*

# Resources:
- [What is RAG?](https://www.youtube.com/watch?v=T-D1OfcDW1M&pp=ygUDcmFn)
- [RAG + Langchain](https://www.youtube.com/watch?v=tcqEUSNCn8I&pp=ygUKcmFnIHB5dGhvbg%3D%3D)
- [RAG with Local LLMs](https://www.youtube.com/watch?v=2TJxpyO3ei4)
- [RAG Basics](https://www.youtube.com/watch?v=dDkynerzV-Q)
- [Langchain Tutorial](https://www.youtube.com/watch?v=J7j5tCB_y4w)
- [RAG Tutorial behind the scenes](https://www.youtube.com/watch?v=swvzKSOEluc)
- [BM25 Indexing in python](https://www.youtube.com/watch?v=ysvpxiPAHLg)
- [Hybrid Search BM25](https://www.youtube.com/watch?v=lYxGYXjfrNI)
- [BM25 Implementation](https://zilliz.com/learn/mastering-bm25-a-deep-dive-into-the-algorithm-and-application-in-milvus)
