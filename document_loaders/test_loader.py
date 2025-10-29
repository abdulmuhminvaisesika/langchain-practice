# from langchain_community.document_loaders import TextLoader

# loader = TextLoader(r"C:\Users\abdul.muhmin\Al&ML\RAG dataset\e-banking_upload_sbi.txt", encoding='utf-8')
# documents = loader.load()

# for doc in documents:
#     print(doc.page_content)


#########################################################################################################



# from langchain_community.document_loaders import CSVLoader

# loader = CSVLoader(file_path=r"C:\Users\abdul.muhmin\Downloads\restaurant 2\ai_career_counselor_bot\venv\Lib\site-packages\numpy\_core\tests\data\umath-validation-set-sin.csv")
# docs = loader.load()

# for doc in docs:
#     print(doc.page_content)


#################################################################################################################


from langchain_community.document_loaders import PyPDFLoader, PyMuPDFLoader, PDFMinerLoader, PDFPlumberLoader, UnstructuredPDFLoader
import fitz                                                                             

loader = PDFPlumberLoader(r"C:\Users\abdul.muhmin\Downloads\structured_metadata_test.pdf")

docs = loader.load()
for doc in docs:
    print(doc.page_content)


################################################################################################################



