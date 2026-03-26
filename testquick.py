from pipeline import MultiSourceRAGPipeline


def main() -> None:
    pipe = MultiSourceRAGPipeline()

    # Ingest data (once or incrementally)
    pipe.ingest_pdf("C:\\Users\\User\\Downloads\\AI Engineering Guidebook.pdf" )
    #pipe.ingest_web(["https://www.dailydoseofds.com/mlops-crash-course-part-2/"])
    #pipe.ingest_youtube("https://www.youtube.com/watch?v=c0m6yaGlZh4")

    # Query
    answer = pipe.query("LLMs heavily rely on which type of neural network architecture?", {"source_type": "pdf"})
    print(answer)


if __name__ == "__main__":
    main()
