from ingestion.pdf_to_txt import convert_pdf_folder_to_txt

if __name__ == "__main__":
    input_folder = "data/raw_knowledge"
    output_folder = "data/raw_knowledge"

    written_files = convert_pdf_folder_to_txt(input_folder, output_folder)

    print(f"Converted {len(written_files)} PDF files to TXT:")
    for path in written_files:
        print(f" - {path}")