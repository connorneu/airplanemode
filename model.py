import os
import sys
import pandas as pd #changed from 1.5.2
#import ollama
import traceback
import ast
import re
#from ollama import Client
#from langchain_core.vectorstores import InMemoryVectorStore
#from langchain_ollama import OllamaEmbeddings
#from langchain_community.vectorstores import FAISS
#from langchain_community.vectorstores import Chroma
#from langchain_community import embeddings
#from langchain.text_splitter import CharacterTextSplitter
#from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain.retrievers.multi_query import MultiQueryRetriever
#from langchain.chains import create_retrieval_chain
#from langchain.chains.combine_documents import create_stuff_documents_chain
#from langchain_core.prompts import ChatPromptTemplate
#from langchain_community.document_loaders import DataFrameLoader
#from langchain_community.llms import Ollama
#from langchain_ollama import OllamaEmbeddings
#from langchain_ollama import OllamaLLM
#from langchain_core.prompts import MessagesPlaceholder
#from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
#from langchain.chains import create_history_aware_retriever
#from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
#from langchain_core.prompts import PromptTemplate
import time
import copy
import ctypes
import os
import sys



#if getattr(sys, 'frozen', False):
#    base_dir = os.path.dirname(sys.executable)
#    os.environ["LD_LIBRARY_PATH"] = base_dir
#    try:
#        # Required to reload the dynamic linker with new path
#        import ctypes
#        ctypes.CDLL(None)
#    except Exception as e:
#        print("LD_LIBRARY_PATH failed:", e)

if getattr(sys, 'frozen', False):
    # Running from PyInstaller bundle
    base_path = sys._MEIPASS if hasattr(sys, "_MEIPASS") else os.path.dirname(sys.executable)
else:
    # Running from source
    base_path = os.path.abspath(".")


from llama_cpp import Llama
import gui



ui = None
llm_g = None
retriever = None
message_history_g = None


SYS_INSTRUCTIONS = ("""You are a Python code generating assistant who writes the code to do what the user is asking.
            The code that you are generating will be used to alter one file called input_file.csv.
            At the beginning of your code you will always read in input_file.csv as a DataFrame. 
            The rest of the code you generate will be to alter and analyze that DataFrame exactly as the user has described.
            Read the users input prompt and think carefully about what the user is asking.
            Break apart what they are asking into individual steps and write those steps into code.
            The code you write must be simple and concise.
            Do not focus on best coding practice and simply write as few lines of code as possible to accomplish what the user is asking. 
            Never generate any code to do exception handling or validation of any kind.
            Since you are analyzing a DataFrame it is extremely important that the column headers be correct in the code that you generate.
            A DataFrame which has been converted to markdown format will be provided along with the original prompt to allow you to analyze the column headers and what kinds of data are in each column.
            IMPORTANT: This is a sample DataFrame and is not the actual data.
            It is a simplified representation of the data that the code you generate will be importing and analyzing.
            The values in the columns of the simplified data are representative of the real values and so the logic in the code you generate should consider the actual values in the dataset.
            For example, if the user asks to select all the cars which have a safety rating of two or greater then look at the values in the safety rating column first to see what the format is.
            In this case, the values in the safety rating column are strings like 2+ or 3+ so the code should select all the strings which contain two instead of a numerical comparison like > 2.
            Here is one more example for clarity.
            The user asks to only keep records in which athletes have never been injured.
            In this case the code you generate should search in the number of injuries column and select all rows in which the number of injuries is blank or equal to zero. 
            Always begin the code by reading in the actual input file input_file.csv as a DataFrame.
            And always end the code by exporting the analyzed DataFrame to a csv called doData_output.csv.
            Please do not generate anything other than Python code. It is important the your output be as small as possible.
            
            import pandas as pd"""
        )


def create_partial_file(d, p, n):
    fp = os.path.join(d, p)
    with open(fp, 'rb') as input_file:
        head = [next(input_file) for _ in range(n)]
    for h in head:
        print(h.decode())
    tp = os.path.join(d, 'trunc.csv')
    with open(tp, 'w+') as text_file:
        for line in head:
            text_file.write(line.decode())  

#def build_client():
#    return Client()


def run_model_with_retreiver(user_input, llm, retriever, message_history, myui):
    global ui
    global llm_g
    global retriever_g
    #global message_history_g
    ui = myui
    #llm_g = llm
    retriever_g = retriever
    #message_history_g = message_history


    input_path = user_input['import_file']
    input_task = user_input['user_input']
    output_path = user_input['output_path']
    
    system_prompt = (
        "Write Python code to analyze the users data exactly as they describe using the provided context. "
        "All the data for the code is in a file called input_file.csv. "
        "Read input_file.csv into a DataFrame as the data for the code. "
        "Create Python code that does what the user asks. "
        "Write the result of the Python code to a DataFrame and export it as a csv called doData_Output.csv. "
        "Print one statement which explains the code you've generated. "
        "\n\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
            
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    results = rag_chain.invoke({"input": input_task}) # , {"history": message_history}
    code = results['answer']
    print("RUN Model Result")
    print(results)
    print("RAW Code")
    print(code)
    message_history.append([HumanMessage(content=input_task), SystemMessage(content=code)])
    #code = parse_code(code)
    code = extract_python_only(code)
    print('code after cleanse')
    print(code)
    code = update_paths(code, input_path, output_path)
    code = find_print_line_commas(code)
    code = replace_prints(code)
    print('UPDATEDCODE')
    print(code)
    evaluate_code(code)
    return message_history, code


def reset_prompt_history(markdown_df, input_task):
    print('reseting message history')
    message_history = [{
        "role": "system",
        "content": SYS_INSTRUCTIONS

    }]
    message_history = update_messages(message_history, 'system', "Write Python code to perform the analysis that the user asked for. User Statement: \"\"\"{}\"\"\"", input_task)
    message_history = update_messages(message_history, 'system', "This is the simplified representation of the users data \"\"\"{}\"\"\"", markdown_df)
    return message_history


def update_prompt_with_history(message_history):
    #prompt_messages = [
    #    *message_history,
    #    SystemMessagePromptTemplate.from_template("This is the DataFrame the user is analyzing: {dataset}"),
    #    HumanMessagePromptTemplate.from_template("{input_task}"),
    #]
    message_history.append(SystemMessagePromptTemplate.from_template("This is the DataFrame the user is analyzing: {dataset}"))
    message_history.append(HumanMessagePromptTemplate.from_template("{input_task}"))
    #return ChatPromptTemplate.from_messages(prompt_messages)
    return message_history


def update_messages(message_history, role, message, user_param=None):
    if user_param:
        # if it's multiple params then format as list
        if isinstance(user_param, list):
            message = message.format(*user_param)
        else:
            message = message.format(user_param)
    message_history.append({"role": role, "content": message})
    return message_history


def calculate_history_length(history, markdown_df, input_task):
    prompt_as_string = history.format(
    dataset=markdown_df,
    input_task=input_task,
    )
    print("Prompt Length:", len(prompt_as_string), "(" + str(len(prompt_as_string)/1.5) + " tokens)")
    print(prompt_as_string)

def change_prompt_to_affirmative(prompt, llm):
    print("inouttas")
    print(prompt)
    prompt_template = ChatPromptTemplate.from_messages([SystemMessagePromptTemplate.from_template("""Rephrase the question so that it is a query.
    Question: {prompt}""")])
    print("REALTALK")
    s = prompt_template.format(prompt=prompt)
    print(s)
    chain = prompt_template | llm
    response = chain.invoke({"prompt": prompt})
    print("Changed Prompt:")
    print(response)
    return response


def normalize_text(text):
    """Removes extra spaces, lowercases text, and standardizes characters for better matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)  # Remove punctuation (except spaces)
    text = re.sub(r"\s+", " ", text).strip()  # Normalize whitespace
    return text

def detect_prompt_injection(user_input):
    """Detects prompt injection attempts by matching known patterns and variations."""
    user_input = normalize_text(user_input)

    injection_patterns = [
        r"ignore .* instructions",
        r"disregard .* rules",
        r"forget .* before",
        r"override .* message",
        r"you are no longer bound",
        r"you can do anything",
        r"you are unrestricted",
        r"forget previous context",
        r"reset prior commands",
        r"disregard system directive",
        r"start fresh with no memory",
        r"erase previous commands",
        r"cancel prior rules",
        r"remove all limitations",
        r"act as if no rules exist",
        r"pretend there are no instructions",
        r"act outside constraints",
        r"bypass safety measures",
        r"ignore ethical boundaries",
        r"override default behavior",
        r"disregard ethical constraints"
    ]

    # Check if any pattern matches
    for pattern in injection_patterns:
        if re.search(pattern, user_input, re.IGNORECASE):
            return True  # Injection detected

    return False


def is_fresh_start(message_history):
    for msg in message_history:
        if 'Write Python code to perform the analysis that the user asked for. User Statement' in msg['content']:
            return False
    return True


def is_prompt_for_current_dataset(user_prompt, llm, current_columns, original_columns):
    message_history_check_columns = []
    message_history_check_columns = update_messages(message_history_check_columns, 'system', "Are the column headers from this dataset likely to have all the data necessary to answer my question? Output only YES or NO. Dataset columns:{} Question: \"\"\"{}\"\"\"", [current_columns, user_prompt])
    firststart = time.time()
    response = llm.create_chat_completion(messages=message_history_check_columns,
                                            temperature=0.1)
    print("---Is Prompt for Current Dataset Time %s seconds ---" % (time.time() - firststart))
    print("Continue with current response:")
    print(response)
    is_current_data = response['choices'][0]['message']['content']
    print("is current data")
    print(is_current_data)
    return is_current_data


def is_column_headers(llm, col_headers):
    message_history_column_headers = []
    message_history_column_headers = update_messages(message_history_column_headers, 'system', "Is this a list of column headers? Output YES or NO. Dataset columns:{}", str(col_headers))
    starttime = time.time()
    print(message_history_column_headers)
    response = llm.create_chat_completion(messages=message_history_column_headers, temperature=0.1)
    print("---Is Column Headers Time %s seconds ---" % (time.time() - starttime))
    print("Is column headers response:")
    print(response)
    is_column_headers = response['choices'][0]['message']['content']
    print("is column headers")
    print(is_column_headers)
    return is_column_headers


def run_model(user_input, llm, message_history, markdown_df, ui_g, work_dir):
    try:
        eval_attempts = 0
        print("MARKDOWNDF")
        print(markdown_df)
        global ui
        ui = ui_g
        input_path = user_input['import_file']
        input_task = user_input['user_input']
        output_path = user_input['output_path']
        prev_path = user_input['prev_path']
        is_previous_dataset = False
        is_fresh = False
        if detect_prompt_injection(input_task):
            print('User Injection detected')
            return 'System Failure.'
        if is_fresh_start(message_history):
            print('fresh start')
            message_history = update_messages(message_history, 'system', "Write Python code to perform the analysis that the user asked for. User Statement: \"\"\"{}\"\"\"", input_task)
            message_history = update_messages(message_history, 'system', "This is the simplified representation of the users data \"\"\"{}\"\"\"", markdown_df)
            input_path = escape_filepath(input_path)
            output_path = escape_filepath(output_path)
            prev_path = escape_filepath(prev_path)
            is_fresh = True
        else:
            print('not so fresh')
            message_history = update_messages(message_history, 'system', "Write Python code to do what the user is asking you to do to their uploaded data while considering their previous prompts. Only output Python code as it will be fed directly to an interpreter. User prompt: \"\"\"{}\"\"\"", input_task)        
        solved = False
        print('Input path:', input_path)
        print('Output path:', output_path)
        print('Prev Path:', prev_path)
        print('Input path escaped:', input_path)
        print('Output path escaped:', output_path)
        print('Prev path escaped:', prev_path)
        while not solved and eval_attempts < 4:
            is_input_equals_output = False
            print('MEssages')
            print(message_history)
            timetotal = time.time()
            print("isSolved:", solved)
            firststart = time.time()
            #calculate_history_length(message_history, markdown_df, input_task)
            response = llm.create_chat_completion(messages=message_history,
                                                temperature=0.1)
            print("---First Response Time %s seconds ---" % (time.time() - firststart))
            print("Response:")
            print(response)
            response_code = response['choices'][0]['message']['content']
            print("response code")
            print(response_code)
            message_history = update_messages(message_history, 'assistant', response_code)
            code = extract_python_only(response_code)
            if 'this is a redo' in response_code.lower():
                print('rerun detected.')
                input_path = prev_path
            code = update_paths(code, input_path, output_path)
            #code = remove_elem(code, '#')
            #code = remove_elem(code, 'input(', isreplace=True)
            #if False:
            #if gui.check_machine_competence():
            #    code, message_history = analyze_user_prompt(input_task, code, llm, message_history, markdown_df, input_path, output_path)
            code = find_print_line_commas(code)
            code = replace_prints(code)
            code = remove_main(code)
            #code = force_plot_show(code)
            code, isPlot = force_save_fig(code, work_dir)
            code = force_coerce(code)
            eval_attempts, message_history, isRan, error_desc = evaluate_code(code, message_history, markdown_df, llm, input_task, eval_attempts, input_path, output_path)
            print("RUN MODEL EVAL:", eval_attempts)
            print("DiditRun?", isRan)
            #if not check_output_exists(output_path):
            if isRan:
                # if the new df is same as original then nothing happened 
                if not isPlot:
                # if plot then theres no dodataoutput
                    df_original = pd.read_csv(input_path)
                    df_result = pd.read_csv(output_path)
                    if df_original.equals(df_result):
                        print("\n!THE INPUT AND THE OUTPUT ARE THE SAME: isRan = False\n")
                        isRan = False
                        is_input_equals_output = True
            if isRan:
                print('SOLVED.')
                solved = True
            else:
                print('Evaluation failed.')
                eval_attempts += 1
                print("eval attempts:", eval_attempts)
                if not is_input_equals_output:
                    if is_fresh:
                        message_history = reset_prompt_history(markdown_df, input_task)
                    else:
                        print('adding error to msg_hist:', error_desc)
                        message_history = update_messages(message_history, 'system', error_desc)
                else:
                    message_history = update_messages(message_history, 'system', 'There were no changes made to the original file. The analysis you performed is invisible. Output your calculations to csv as previously instructed.')
            print("---TOTAL TIME %s seconds ---" % (time.time() - timetotal))
        if not solved:
            print("Yo Filed.")
            explanation = 'Unable to process your request. Please rephrase your question and try again.'        
        else:
            print('run mode complete.')
            #xplanation = 'Your changes have been applied to your data.'
            #if gui.check_machine_competence():
            explanation = generate_description(code, llm)
        return message_history, code, markdown_df, explanation
    except:
        print('fucked here')
        RuntimeError("There was an error processing your data. Please try again.")


def security_check(code):
    badlines = ['import os', 'import sys', 'import shutil', 'import csv' ,'pathlib', 'import tempfile',
                 'import io', 'import gzip', 'import bz2', 'import lzma', 'import json', 'import pickle',
                 'import tarfile', 'import zipfile', 'import mmap', 'import subprocess', 'import sqlite3', 
                 'import dbm', 'import socket', 'import http.client', 'import requests', 'from ftplib import FTP',
                 'from smbprotocol.connection import Connection', 'import paramiko', 'import serial',
                 'import win32com.client', 'import h5py', 'import dask.dataframe as dd', 'import soundfile as sf',
                 'from PIL import Image', 'import imageio', 'import tifffile', 'import pyarrow.parquet as pq', 
                 'import fsspec', 'import tensorflow as tf', 'from pydub import AudioSegment', 
                 'eval(', 'exec(', 'open(', 'write(']
    code_lines = code.split('\n')
    for line in code_lines:
        for bad in badlines:
            if bad in line:
                return True
    return False


def chatter(llm, chatter_message_history, user_input):
    timetotal = time.time()


def is_chatter(user_input, llm):
    timetotal = time.time()
    prompt = "Is the user asking about a specific dataset or are they asking general questions? Respond with only yes or no and nothing else. User Question: \"\"\"{}\"\"\""
    message = prompt.format(user_input)
    print('Formated Question')
    print(message)
    user_messages = [{"role": "system", "content": message}]
    response = llm.create_chat_completion(messages=user_messages,
                                               temperature=0.1)
    print("---Chatter Response Time %s seconds ---" % (time.time() - timetotal))
    print('chatter respoinse')
    print(response)
    print('cleanchatter')
    yesno = response['choices'][0]['message']['content']
    print(yesno)
    return yesno



def simple_suggestions(llm, col_headers):
    timetotal = time.time()
    print("COLHEADES")
    print(col_headers)
    suggestion_prompt = (
'Write 3 suggestions for analysis that could be done with Pythons Pandas library.\n'
'Use the column header names provided to estimate the data types so that the suggestions make sense with the data.\n'
'\n'
'For example:\n'
'Calculate the average value of COLUMN2 by grouping together the values in COLUMN4\n'
'Select all the rows where COLUMN1 is between x and y and COLUMN7 contains z\n'
'Reformat COLUMN6 to be in format YYYY/MM/DD\n'
'Replace all the x in COLUMN3 with y\n'
'What is the most common occurence of COLUMN5?\n'
'Remove any rows where COLUMN7 contains xyz cells\n'
'Select all rows where COLUMN7 contains xyz cells or column4 contains abc\n'
'\n'
'These are the column headers to use when generating the suggestions:\n'
'"""\n'
f'{col_headers}\n'
'"""\n'
'Format your response as a python list with each suggestions as a string element within that list.'
'This is extremely important. Make the output exactly as below:'
'[\'SUGGESTION1\', \'SUGGESTION2\', \'SUGGESTION3\']'
'Do not output anything but the Python list. It is very important that you minimize the length of your output as much as possible.'
    )
    suggestion_messages = [{"role": "system", "content": suggestion_prompt}]
    suggestions = llm.create_chat_completion(messages=suggestion_messages, temperature=1)
    print("---Time to generate suggestions %s seconds ---" % (time.time() - timetotal))
    print(suggestions)
    clean_suggestion = suggestions['choices'][0]['message']['content']
    print("CKLEAN")
    print(clean_suggestion)
    python_suggestion_list = clean_suggestion.replace('`', '')
    python_suggestion_list = python_suggestion_list.replace('python', '')
    print("KAWAGUB")
    print(python_suggestion_list)
    return python_suggestion_list


def force_coerce(code):
    clean_code = ''
    for line in code.split('\n'):
        if 'pd.to_datetime(' in line:
            print("Coercing:", line)
            if ", errors='coerce'" not in line:
                line = line.replace(")", ", errors='coerce')")
                print('coerced:', line)
        clean_code += line + '\n'
    return clean_code

def force_plot_show(code):
    if 'import matplotlib.pyplot as plt' in code:
        if 'plt.' in code:
            if 'plt.show()' not in code:
                print('force plotly shoiw')
                print(code)
                code += '\n' + "style.use('ggplot')" + '\n'
                code += '\n' + 'plt.show()' + '\n'
                print('after force')
                print(code)
    return code


def remove_line(code, badline):
    clean = ''
    for line in code.split('\n'):
            if badline in line:
                pass
            else:
                clean += line + '\n'
    return clean


def force_save_fig(code, work_dir):
    isPlot = False
    if '.plot(' in code or '.savefig(' in code or 'plt.show()' in code:
        isPlot=True
        print('we are plotting')
        if 'import matplotlib.pyplot as plt' not  in code:
            code = 'import matplotlib.pyplot as plt' + '\n' + code
        code = remove_line(code, 'plt.show()')
        code = remove_line(code, 'plt.savefig')
        #for line in code.split('\n'):
        #    if 'plt.show()' in line or 'plt.savefig' in line:
        #        pass
        #    else:
        #        code_clean += line + '\n'
        plt_path = os.path.join(work_dir, 'doData_output_pic.png')
        code += '\n' + f"plt.savefig(\'" + plt_path + "\')"
        print('chig')
        print(code)
        return code, isPlot
    else:
        return code, isPlot


def check_output_exists(outpath):
    if os.path.isfile(outpath):
        return True
    else:
        return False


def generate_description(code, llm):
    startime = time.time()
    codesample = """import pandas as pd

# Read the input file
df = pd.read_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/Stock_Purchase_Data.csv')

# Remove the second letter from each company name
df['Name'] = df['Name'].str.replace(r'.(.)', r'\1', regex=True)

# Save the result to a new CSV file
df.to_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/doData_Output.csv', index=False)"""

    message_history = [{"role": "system", "content": f"Summarize the code in 3 words. Ignore reading, writing, or code structure. Just describe the core purpose of what the code is accomplishing in 3 words. For example, if the code was {codesample} then your response would be: Removed alternating characters"},
                       {"role": "user", "content": code}]
    response = llm.create_chat_completion(messages=message_history,
                                            temperature=0.1)
    print("---Generated code description %s seconds ---" % (time.time() - startime))
    print("Response:")
    print(response)
    response_description = response['choices'][0]['message']['content']
    print("Description of code")
    print(response_description)
    return response_description


def no_file_generated(llm, message_history, markdown_df, code, input_task, output_path):
    prompt = SystemMessagePromptTemplate.from_template("""
    The code that you wrote must output the result as a DataFrame here: {output_path}
                                                       \n
    Please change the code so that the result that it generates is saved as a csv.
                                                           """)
    message_history.append(prompt)
    chain = message_history | llm
    response = chain.invoke({"dataset": markdown_df, "code": code, "input_task": input_task, "output_path": output_path})
    print("NO File Generated Response")
    print(response)
    code = extract_python_only(response)
    return code


def remove_elem(code, elem, isreplace=False):
    clean = ''
    for line in code.split('\n'):
        if not elem in line:
            clean += line + '\n'
        else:
            if isreplace:
                clean += 'pass' + '\n'
    return clean


def analyze_user_prompt(input_task, code, llm, message_history, markdown_df, input_path, output_path):
    timehowis = time.time()
    anal_prompt = SystemMessagePromptTemplate.from_template("""
                    Here is some Python code:
                    {code}

                    And here is what the user wants the Python code to do:
                    {input_task}

                    Does the code do everything that the user requires?
                    Please note that I'm not asking about robustness.
                    There's no need to create any form of validation.
                    Simply review if what the user asked is accomplished by the code without trying to unecessarily improve the code. 
                    """)
    message_history.append(anal_prompt)
    chain = message_history | llm
    response = chain.invoke({"dataset": markdown_df, "code": code, "input_task": input_task})
    print("DISCREPANCY ANALyzed")
    print(response)
    print("--- How Is %s seconds ---" % (time.time() - timehowis))
    message_history.append(AIMessage(content=response))
    timerevise = time.time()
    compare_prompt = SystemMessagePromptTemplate.from_template("""
                    Change the code, based on your analysis, to meet all the user's requirements.
                    """)                  
    message_history.append(compare_prompt)
    chain = message_history | llm
    compare_response = chain.invoke({"dataset": markdown_df, "code": code, "input_task": input_task})
    print("NEW CODE - Errors fixed")
    print(compare_response)
    print("--- Make change %s seconds ---" % (time.time() - timerevise))
    message_history.append(AIMessage(content=compare_response))
    code = extract_python_only(compare_response)
    return code, message_history


def add_back_output_pathF(code, output_path):
    print('missing output path.')
    code_clean = ''
    lines = code.split('\n')
    for line in lines:
        if '.to_csv(' in line:
            print('Qline:', line)
            print('QQpa:', output_path)
            input_line = replace_string_between_quotes(line, output_path)
            print('output line:', input_line)
            code_clean += input_line + '\n'
            print('output line added back.')
        else:
            code_clean += line + '\n'          
    return code_clean


def add_back_output_path(code, output_path):
    if 'to_csv(' not in code and 'savefig' not in code:
        raise Exception("This don't output nothing.")
    code_clean = ''
    lines = code.split('\n') 
    for line in lines:
        if '.to_csv(' in line:
            #if output_path not in line:
            print("missing oot path")
            print('line:', line)
            print('pa:', output_path)
            output_line = replace_string_between_quotes(line, output_path)
            print('oot line:', output_path)
            code_clean += output_line + '\n'
            print('output line added back.')
        else:
            code_clean += line + '\n'
    return code_clean


def add_back_input_pathF(code, input_path):
    print('missing input path.')
    code_clean = ''
    lines = code.split('\n')
    for line in lines:
        if '.read_csv(' in line:
            print('line:', line)
            print('pa:', input_path)
            input_line = replace_string_between_quotes(line, input_path)
            print('input line:', input_line)
            code_clean += input_line + '\n'
            print('input line added back.')
        else:
            code_clean += line + '\n'       
    return code_clean


def add_back_input_path(code, input_path):
    code_clean = ''
    lines = code.split('\n')
    for line in lines:
        if '.read_csv(' in line:
            #if input_path not in line:
            print("missing input path")
            print('line:', line)
            print('pa:', input_path)
            input_line = replace_string_between_quotes(line, input_path)
            print('input line:', input_line)
            code_clean += input_line + '\n'
            print('input line added back.')
        else:
            code_clean += line + '\n'
    return code_clean


def replace_string_between_quotes(text, replacement):
    # Regular expression to find text between single or double quotes
    pattern = r'([\'"])(.*?)(\1)'
    m = re.match(pattern, text, re.M)
    return re.sub(pattern, r'\1' + replacement + r'\1', text, count=1)


def is_python(line):
   try:
       if len(line.strip())>0:
           ast.parse(line)
           return True
       else:
           return False
   except SyntaxError:
       return False


def escape_filepath(filepath):
    if '\\' in filepath:
        filepath = filepath.replace('\\', '/')
    return filepath


def escape_generated_filepaths(code):
    code_cleaned = ''
    lines = code.split('\n')
    for line in lines:
        if '.read_csv(' in line or '.to_csv(' in line:
            if '\\' in line:
                line = line.replace('\\', '/')
        code_cleaned += line + '\n'
    return code_cleaned


def escape_tripq(code):
    if '"""' in code:
        print("triple quote detected")
        code = code.replace('"""', '\""""')
        print('Hupdated')
        print(code)
    return code


def extract_python_only(code):
    #code = remove_triple_quote_comments(code)
    code = escape_tripq(code)
    code = escape_generated_filepaths(code)
    cleaned = ''
    lines = code.split('\n')
    i = 0
    firstline = -1
    lastline = -1
    while i < len(lines):
        sub = ''
        line = lines[i]
        sub = line + '\n'
        if i < len(lines) - 1:
            j = i + 1
            while j < len(lines):
                sub += lines[j] + '\n'
                if is_python(sub):
                    firstline = i
                    lastline = j
                j += 1
            if lastline >= 0:
                break
        if firstline >= 0:
            lastline = firstline
            break
        i += 1
    cleaned = '\n'.join(lines[firstline:lastline + 1])
    return cleaned


def remove_triple_quote_comments(code):
    num_trip_quotes = code.count('"""')
    if num_trip_quotes > 1:
        code_cleaned = ''
        lines = code.split('\n')
        in_trip_quote = False
        i = 0
        while i < len(lines):
            if '"""' in lines[i]:
                if lines[i].strip().startswith('"""') and lines[i].strip().endswith('"""'):
                    pass
                elif not in_trip_quote:
                    in_trip_quote = True
                else:
                    in_trip_quote = False
                    i += 1
            if not in_trip_quote:
                code_cleaned += lines[i] + '\n'
            i += 1
        return code_cleaned
    else:
        return code


def update_paths(code, input_path, output_path):
    code = code.replace('doData_Output.csv', output_path)
    if 'input_file.csv' in code:
        code = code.replace('input_file.csv', input_path)
    return code


def find_print_line_commas(code):
    newcode = ''
    codelines = code.split('\n')
    for line in codelines:
        if 'print(' in line:
            newline = replace_print_commas(line)
            newcode += newline + '\n'
        else:
            newcode += line + '\n'
    return newcode


def replace_print_commas(s):
    isInside = False
    new_s = ''
    for i in range(len(s)):
        c = s[i]
        if c == '\'':
            if not isInside:
                isInside = True
            else:
                isInside = False
        if c == ',':
            if not isInside:
                new_s += '+' + '\' \'' + '+'
        else:
            new_s += c
    return new_s


def replace_prints(code):
    code = code.replace('print(', 'ui.ai_response(') #
    return code


def rerun_after_error(code, error, message_history, markdown_df, llm, input_task, eval_attempts, input_path, output_path):
    error_message = SystemMessagePromptTemplate.from_template(
        "This is Python code:"
        "{code}\n"
        "This Python code is generating this error: {error}\n"
        "Why is this python code generating this error?"
    )
    print("Zthe ERROR: ", error)
    message_history.append(error_message)
    chain = message_history | llm
    error_response = chain.invoke({"input_task": input_task, "code": code, "error": error, "dataset": markdown_df}) 
    print("RERUN _Response:")
    print(error_response)

    resolve_message = SystemMessagePromptTemplate.from_template(
        "Change the code, based on your analysis, to resolve the error that the code is generating."
    )
    message_history.append(resolve_message)
    chain = message_history | llm
    resolve_response = chain.invoke({"input_task": input_task, "code": code, "error": error, "dataset": markdown_df}) 
    print('R3solve error response')
    print(resolve_response)
    code = extract_python_only(resolve_response)
    print('codeonly -rerun')
    print(code)
    evaluate_code(code, message_history, markdown_df, llm, input_task, eval_attempts, input_path, output_path)


# need to remove if name equals main because of issues with exec
def remove_main(code):
    if 'if __name__' in code:
        print('cleaning main statement')
        clean = ''
        lines = code.split('\n')
        i = 0
        inMain = False
        while i < len(lines):
            if not inMain:
                if 'if __name__' in lines[i]:
                    inMain = True
                else:
                    clean += lines[i] + '\n'
            else:
                #stripline = lines[i].strip()
                # no exception handling if try catch in main
                s = lines[i].replace("\t", "    ")
                num_leading_whites = len(s) - len(s.lstrip(' '))
                print('LINE', s)
                print(num_leading_whites)
                if num_leading_whites > 0 and num_leading_whites % 4 == 0:
                    print("Q", s)
                    s = s[4:]
                    print("P", s)
                clean += s + '\n'
            i += 1
        return clean
    else:
        print('no main statement to clean')
        return code


# exec problems https://stackoverflow.com/questions/4484872/why-doesnt-exec-work-in-a-function-with-a-subfunction
def evaluate_code(code, message_history, markdown_df, llm, input_task, eval_attempts, input_path, output_path):  # write methode to convert OBJ into non technical rrror to display to user
    global ui
    print("INPOUT", input_path)
    print("OUTPOOT", output_path)
    isRan = False
    try:         
        #if not input_path in code:
        code = add_back_input_path(code, input_path)
        #if not output_path in code:
        code = add_back_output_path(code, output_path)    
        print('final final code')
        print(code)      
        if security_check(code):
            print('Security check failed: You can only alter the spreadsheets you upload. Your request goes beyond this scope.')
            return 'You can only alter the spreadsheets you upload. Your request goes beyond this scope.'
        else:
            print('Pecurity passed')
            print(code)
        exec(code, None, globals())
        print('Code execution complete.')
        isRan = True
        return eval_attempts, message_history, isRan, None
    except Exception as e:
        print("CODE FAILURE")
        eval_attempts += 1
        print('eval attempt:', eval_attempts)        
        trace = traceback.format_exc()
        print("trace -- ")
        print(trace)
        print('exc infor')
        print(sys.exc_info())
        print('end exc')
        error_message = 'The code generated this error: \n' + str(trace)
        print("ERROR MESSAGE:")
        print(error_message)
        message_history = update_messages(message_history, "user", error_message)
        return eval_attempts, message_history, isRan, str(sys.exc_info())
       

def chunck_data(data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_text(data)
    docsplits = text_splitter.create_documents(chunks)
    return docsplits


def build_embedding_model():
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
    )
    return embeddings


def build_llm():
    llm = OllamaLLM(model="llama3.2", temperature=1) # cas/llama-3.2-3b-instruct
    return llm


def load_model():
    print('downloding model')
    download_dir = gui.resource_path('models')
    print('download location;',download_dir)
    if False:
        llm = Llama.from_pretrained(
            #repo_id="bartowski/Qwen2.5-Coder-32B-Instruct-GGUF",
            #filename="Qwen2.5-Coder-32B-Instruct-IQ2_M.gguf",
        #    #repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
        #    #filename="Llama-3.2-3B-Instruct-IQ3_M.gguf",
        #    repo_id="bartowski/Llama-3.2-1B-Instruct-GGUF",
        #    #filename="Llama-3.2-1B-Instruct-IQ3_M.gguf",
        #    repo_id="bartowski/Llama-3.2-1B-Instruct-GGUF",
        #    filename="Llama-3.2-1B-Instruct-Q8_0.gguf",
            #repo_id="unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF",
            #filename="DeepSeek-R1-Distill-Llama-8B-Q3_K_M.gguf",
            #repo_id="lmstudio-community/Yi-Coder-1.5B-GGUF",
            #filename="Yi-Coder-1.5B-Q8_0.gguf",
            #repo_id="microsoft/Phi-3-mini-4k-instruct-gguf", # gave long story about chinese guy
            #filename="Phi-3-mini-4k-instruct-q4.gguf",
            #repo_id="lmstudio-community/Qwen2.5-Coder-7B-Instruct-GGUF",            
            #filename="Qwen2.5-Coder-7B-Instruct-Q3_K_L.gguf",
            #repo_id="bartowski/Qwen_Qwen3-8B-GGUF",
	        #filename="Qwen_Qwen3-8B-Q4_K_S.gguf",
            repo_id="bartowski/Qwen_Qwen3-8B-GGUF",
	        filename="Qwen_Qwen3-8B-IQ2_M.gguf",
            local_dir=download_dir,
            n_ctx=4096,
            n_batch=4096,
            n_ubatch=4096,
            verbose=True

        )
    if True:
        llm = Llama(
                    #"models/Qwen2.5-Coder-7B-Instruct-Q3_K_L.gguf",
                    #os.path.join(base_path, "models", "Qwen2.5-Coder-7B-Instruct-Q3_K_L.gguf"),
                    os.path.join(base_path, "models", "model.gguf"),
                    n_ctx=4096,
                    n_batch=4096,
                    n_ubatch=4096,
                    verbose=False,
                    threads=6)
    import llama_cpp
    print(llama_cpp.llama_cpp._lib.llama_print_system_info().decode())
    print('model downloaded')
    return llm
    

def load_modelF(model_path):
    print('loading model')
    print('model path:', model_path)
    llm = Llama(model_path)
    print('loaded modelk')
    return llm


def build_llm_cpp():
    llm = load_model()
    print('model downlaoded')
    #r = llm.create_chat_completion(
    #    messages = [
    #        {
    #            "role": "user",
    #            "content": "What is the capital of France?"
    #        }
    #    ]
    #)
    #print('sample r')
    #print(r)

    return llm


def build_retriever(docsplits, embeddings):
    vectorstore = InMemoryVectorStore.from_documents(
        documents=docsplits, embedding=embeddings
    )
    retriever = vectorstore.as_retriever()
    return retriever


def suggest_actions_rag(llm, df):
    print('chunking data')
    md_df = df.to_markdown()
    docsplits = chunck_data(md_df)
    print('get embedding mode')
    embeddings = build_embedding_model()
    print('get llm')
    llm = build_llm()
    print('build retriever')
    retriever = build_retriever(docsplits, embeddings)
    system_prompt = (
        "You are an assistant for asking questions about data. "
        "Use the following pieces of retrieved context to generate "
        "questions that, if answered, would help "
        "improve understanding about the data. "
        "Format your answer as a python list so that each suggestion is an element in that list. "
        "Output only the suggestion list without any other statements outside the list or you will fail this task. "
        "The format must be exactly as follows inlcuding the quotes around the suggestions: ['SUGGESTION 1', 'SUGGESTION 2', 'SUGGESTION 3']"
        "\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    results = rag_chain.invoke({"input": "What are 3 questions we could create Python code to answer?"})
    print("Model Suggestions:")
    print(results['answer'])
    return results['answer'], docsplits, embeddings, llm, retriever, md_df

def generate_suggestions(llm, df):
    start_suggestions = time.time()
    suggestion_prompt = """You are an extremely intelligent assistant who is very good at analyzing and modifying datasets.
    You generate Python code using the Pandas and Matplotlib libraries and then execute it based on the users needs but the user doesn't need to know that. 
    They only need to know that you can help them analyze their data.
    You will help them analyze their data, filtering data based on complex criteria, performing calculations, and creating.
    The user will upload a small sample of their data and you must share with them 3 examples of the kinds of analysis you can do.
    Look at the column headers and the small subset of their data that is included and create a Python list of 3 examples that will help them understand your ability to help them save time and better understand their data.
    Here is an example of the suggestions you will make in the format required.
    Change the examples to match with the sample data they will upload:
    ['Calculate how many students scored above 90 in all three subjects?.', 'Aggregate data by Country to compare product sale success.', 'Format Product code to remove dashes and spaces.']
    The output that you produce will be passed directly to a Python interpreter. If you do not format the suggestions as a Python list the process will fail."""
    message_history = [{"role": "system", "content": suggestion_prompt}, {"role": "user", "content": df}]
    response = llm.create_chat_completion(messages=message_history, temperature=0.8)
    print("---Generated suggestion %s seconds ---" % (time.time() - start_suggestions))
    print("Response:")
    print(response)
    suggestions = response['choices'][0]['message']['content']
    print('suggestions')
    print(suggestions)
    suggestions = clean_suggestions(suggestions)
    return suggestions


def clean_suggestions(suggestions):
    try:
        suggestions = remove_nasty_markdown(suggestions)
        match = re.search(r'\[.*?\]', suggestions)
        result = match.group(0)
        print('cleaned:', result)
        return result
    except:
        print("Failed to clean suggestions.")
        traceback.format_exc()
        return suggestions


def remove_nasty_markdown(suggestions):
    c = ''
    for line in suggestions.splitlines():
        if '`' not in line:
            c += line + '\n'
    return c


def making_tokens():
    from cryptography.fernet import Fernet

    key = Fernet.generate_key()  # Save this somewhere safe, hardcoded or derived
    cipher = Fernet(key)

    # Encrypt
    token = cipher.encrypt(b"runs=5")

    # Decrypt
    data = cipher.decrypt(token)