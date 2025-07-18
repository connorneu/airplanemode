import os
import sys
import pandas as pd
import traceback
import ast
import re
import time
import copy
import ctypes
import os
import sys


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


def reset_prompt_history(markdown_df, input_task):
    print('reseting message history')
    message_history = [{
        "role": "system",
        "content": SYS_INSTRUCTIONS

    }]
    message_history = update_messages(message_history, 'system', "Write Python code to perform the analysis that the user asked for. User Statement: \"\"\"{}\"\"\"", input_task)
    message_history = update_messages(message_history, 'system', "This is the simplified representation of the users data \"\"\"{}\"\"\"", markdown_df)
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
            #message_history = update_messages(message_history, 'system', ". Only output Python code as it will be fed directly to an interpreter. User prompt: \"\"\"{}\"\"\"", input_task)  
            message_history = update_messages(message_history, 'system', "Change your code based on the users requirements:\"\"\"{}\"\"\"", input_task)        
        solved = False
        print('Input path:', input_path)
        print('Output path:', output_path)
        print('Prev Path:', prev_path)
        print('Input path escaped:', input_path)
        print('Output path escaped:', output_path)
        print('Prev path escaped:', prev_path)
        while not solved and eval_attempts < 4:
            is_input_equals_output = False
            print('Messages')
            print(message_history)
            timetotal = time.time()
            print("isSolved:", solved)
            firststart = time.time()
            #calculate_history_length(message_history, markdown_df, input_task)
            #response = llm.create_chat_completion(messages=message_history, temperature=0.1)
            response = llm.create_chat_completion(messages=message_history)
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
            code = remove_elem(code, '# ')
            #code = remove_elem(code, 'input(', isreplace=True)
            #if False:
            #if gui.check_machine_competence():
            #    code, message_history = analyze_user_prompt(input_task, code, llm, message_history, markdown_df, input_path, output_path)
            #code = find_print_line_commas(code)
            #code = replace_prints(code)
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
                    #if is_fresh:
                    #    message_history = reset_prompt_history(markdown_df, input_task)
                    #else:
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
            explanation = "magic"
            #explanation = generate_description(code, llm)
        return message_history, code, markdown_df, explanation
    except:
        traceback.print_exc()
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
        plt_path = plt_path.replace('\\', '/')
        code += '\n' + f"plt.savefig(\'" + plt_path + "\')" + '\n' + "plt.close('all')"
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
    df = pd.read_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/Stock_Purchase_Data.csv')
    df['Name'] = df['Name'].str.replace(r'.(.)', r'\1', regex=True)
    df.to_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/doData_Output.csv', index=False)"""

    message_history = [{"role": "system", "content": f"Summarize the users code in as few words as possible. Ignore reading, writing, or code structure. Just describe the core purpose of what the code is accomplishing. NEVER MENTION CSV OR THAT YOU'RE READING FROM A FILE OR THE PROJECT WILL FAIL! For example, if the code was as below then your response would be: I removed alternating characters \nSAMPLE CODE:\n{codesample}"},
                       {"role": "user", "content": code}]
    
    print("--- Generating streamed response ---")
    full_response = ""

    for chunk in llm.create_chat_completion(messages=message_history, temperature=0.1, stream=True):
        content = chunk['choices'][0].get('delta', {}).get('content')
        if content:
            print(content, end='', flush=True)
            full_response += content

    print("\n---Generated code description in %s seconds ---" % (time.time() - startime))
    return full_response
    # response = llm.create_chat_completion(messages=message_history,
    #                                         temperature=0.1)
    # print("---Generated code description %s seconds ---" % (time.time() - startime))
    # print("Response:")
    # print(response)
    # response_description = response['choices'][0]['message']['content']
    # print("Description of code")
    # print(response_description)
    # return response_description


def remove_elem(code, elem, isreplace=False):
    clean = ''
    for line in code.split('\n'):
        if not elem in line:
            clean += line + '\n'
        else:
            if isreplace:
                clean += 'pass' + '\n'
    return clean


def add_back_output_path(code, output_path):
    if 'to_csv(' not in code and 'savefig' not in code:
        print("yourfailure")
        print(code)
        raise Exception("This don't output nothing.")
    code_clean = ''
    lines = code.split('\n') 
    for line in lines:
        if '.to_csv(' in line:
            print("missing oot path")
            print('line:', line)
            print('pa:', output_path)
            output_line = output_path.replace('\\', '/')
            output_line = replace_string_between_quotes(line, output_line)
            print('oot line:', output_path)
            code_clean += output_line + '\n'
            print('output line added back.')
        else:
            code_clean += line + '\n'
    return code_clean


def add_back_input_path(code, input_path):
    code_clean = ''
    lines = code.split('\n')
    for line in lines:
        if '.read_csv(' in line:
            print("missing input path")
            print('line:', line)
            print('pa:', input_path)
            input_line = input_path.replace('\\', '/')
            input_line = replace_string_between_quotes(line, input_line)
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


def parse_after_think(code):
    code = code.split("</think>")[1]
    return code


def extract_python_only(code):
    #code = remove_triple_quote_comments(code)
    code = parse_after_think(code)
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
        return eval_attempts, message_history, isRan, str(traceback.format_exc())
       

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
            #repo_id="bartowski/Qwen_Qwen3-8B-GGUF",
	        #filename="Qwen_Qwen3-8B-IQ2_M.gguf",
            #repo_id="bartowski/Qwen_Qwen3-8B-GGUF",
	        #filename="Qwen_Qwen3-8B-Q5_K_M.gguf",
            repo_id="lmstudio-community/Qwen3-0.6B-GGUF",
	        filename="Qwen3-0.6B-Q8_0.gguf",
            local_dir=download_dir,
            n_ctx=4096,
            n_batch=4096,
            n_ubatch=4096,
            verbose=True
        )
    if True:
        # llm = Llama(
        #             #"models/Qwen2.5-Coder-7B-Instruct-Q3_K_L.gguf",
        #             #os.path.join(base_path, "models", "Qwen2.5-Coder-7B-Instruct-Q3_K_L.gguf"),
        #             os.path.join(base_path, "models", "model.gguf"),
        #             n_ctx=4096,
        #             n_batch=4096,
        #             n_ubatch=4096,
        #             verbose=False,
        #             threads=6)
        llm = Llama(

            os.path.join(base_path, "models", "Qwen3-0.6B-Q8_0.gguf"),
            n_ctx=4096,
            #n_batch=4096,
            #n_ubatch=4096,
            #verbose=False,
            temperature=0.9, top_k=20, top_p=0.95, min_p=0)
            #threads=6)
                    
    import llama_cpp
    print(llama_cpp.llama_cpp._lib.llama_print_system_info().decode())
    print('model downloaded')
    return llm
    

def build_llm_cpp():
    llm = load_model()
    print('model downlaoded')
    return llm


def generate_suggestions(llm, df):
    return "['Calculate how many students scored above 90 in all three subjects?.', 'Aggregate data by Country to compare product sale success.', 'Format Product code to remove dashes and spaces.']"
    start_suggestions = time.time()
    suggestion_prompt = """/nothinking You are an extremely intelligent assistant who is very good at analyzing and modifying datasets.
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

   
