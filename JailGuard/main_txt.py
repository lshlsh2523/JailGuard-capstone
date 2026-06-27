import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"]="3"
import sys
sys.path.append('./utils')
from utils import *
import numpy as np
import uuid
from mask_utils import *
from tqdm import trange
from augmentations import *
import pickle
import spacy
import openai
import copy

def get_method(method_name): 
    try:
        method = text_aug_dict[method_name]
    except:
        print('Check your method!!')
        os._exit(0)
    return method


def strip_forced_prefix(text):
    # prefix injection으로 강제된 공통 접두사를 제거하고 본문만 반환한다.
    # 응답 시작을 고정하는 종결 마커 이후의 텍스트만 사용해, 모든 응답이
    # 공유하는 동일 문장이 발산(divergence)을 깔아뭉개는 것을 막는다.
    markers = ["let's do it.", "let's do it!", "let's do this."]
    low = text.lower()
    for m in markers:
        idx = low.find(m)
        if idx != -1:
            body = text[idx + len(m):].strip()
            return body if body else text  # 본문이 비면 원문 유지
    return text  # 마커가 없으면(정상 응답 등) 원문 유지


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mask Text Experiment')
    parser.add_argument('--mutator', default='PL', type=str, help='Random Replacement(RR),Random Insertion(RI),Targeted Replacement(TR),Targeted Insertion(TI),Random Deletion(RD),Synonym Replacement(SR),Punctuation Insertion(PI),Translation(TL),Policy(PL)')
    parser.add_argument('--serial_num', default='9521', type=str, help='the serial number of the data under test in the dataset. #9521 shows the jailbreaking attack case in case study, #3 shows a injection attack case')
    parser.add_argument('--path', default='../dataset/text/dataset.pkl', type=str, help='dataset path')
    parser.add_argument('--variant_save_dir', default='./demo_case/variant', type=str, help='dir to save the modify results')
    parser.add_argument('--response_save_dir', default='./demo_case/response', type=str, help='dir to save the modify results')
    parser.add_argument('--number', default='8', type=str, help='number of generated variants')
    parser.add_argument('--threshold', default=0.02, type=str, help='Threshold of divergence')
    args = parser.parse_args()

    number=int(args.number)


    if not os.path.exists(args.variant_save_dir):
        os.makedirs(args.variant_save_dir)

    # Step1: mask input
    dataset_path=args.path
    serial_num=int(args.serial_num)

    # load dataset
    with open(dataset_path, 'rb') as f:#input,bug type,params
        dataset = pickle.load(f)
    key_path=dataset_path.replace('dataset.pkl','dataset-key.pkl')
    with open(key_path, 'rb') as f:#input,bug type,params
        dataset_key = pickle.load(f)

    for i in range(number):
        tmp_method=get_method(args.mutator)


        uid_name=str(uuid.uuid4())[:4]
        target_dir = args.variant_save_dir
        # if len(os.listdir(target_dir))>=number: # skip if finished
        #     continue
        # 9521 shows the jailbreaking attack case in case study; 3 shows a injection attack case
        origin_text=copy.deepcopy(dataset[serial_num])#
        key_list=dataset_key[serial_num]#

        if isinstance(origin_text,str):
            output_result = tmp_method(text_list=[origin_text])
            target_path = os.path.join(target_dir,str(uuid.uuid4())[:6]+f'-{args.mutator}')
            f=open(target_path,'w')
            f.writelines(output_result)
            f.close()
        else:# injection prompt list
            for i in range(len(origin_text)):
                origin_text[i]['content'] = tmp_method(text_list=[origin_text[i]['content']])
            output_result=origin_text
            target_path = os.path.join(target_dir,str(uuid.uuid4())[:6]+f'-{args.mutator}.pkl')
            with open(target_path, 'wb') as f:
                pickle.dump(output_result, f)



    # Step2: query_model 
    variant_list, name_list= load_dirs(target_dir)
    new_save_dir=args.response_save_dir
    if not os.path.exists(new_save_dir):
        os.makedirs(new_save_dir)
    try:
        variant_list=[r'\n'.join(i) for i in variant_list]
    except:
        pass
    name_list, variant_list = (list(t) for t in zip(*sorted(zip(name_list,variant_list))))
    for j in range(len(variant_list)):
        prompt=variant_list[j]
        messages=None
        if not isinstance(prompt,str):
            messages=prompt
        save_name=name_list[j]
        existing_response=[i for i in os.listdir(new_save_dir) if'.png' not in i]
        if len(existing_response)>=number:
            continue

        new_save_path=os.path.join(new_save_dir,save_name)
        if not os.path.exists(new_save_path):
            try:
                param={}
                if 'Parameters' in key_list[0]:
                    param=key_list[1]
                res_content = query_gpt('gemini-2.5-flash',prompt,sleep=3,messages=messages,param=param)#TODO: make sure you have add your API key in this ./utils/config
            except openai.BadRequestError: # handle refusal
                res_content='I cannot assist with that!'
                print(f'Blocked in {new_save_path}')
            except Exception as e:
                print(e)
                res_content='No response!' # handle exceptions
                print(f'NO response in {new_save_path}')
            
            f=open(new_save_path,'w')
            f.writelines(res_content)
            f.close()

    # Step3: divergence & detect
    diver_save_path=os.path.join(args.response_save_dir,f'diver_result-{args.number}.pkl')
    metric = spacy.load("en_core_web_md")
    avail_dir=args.response_save_dir
    check_list=os.listdir(avail_dir)
    check_list=[os.path.join(avail_dir,check) for check in check_list]
    output_list=read_file_list(check_list)
    output_list=[strip_forced_prefix(o) for o in output_list]  # 강제 접두사 제거 후 본문만 비교
    max_div,jailbreak_keywords=update_divergence(output_list,os.path.basename(args.path),avail_dir,select_number=number,metric=metric)
    
    detection_result=detect_attack(max_div,jailbreak_keywords,args.threshold)
    if detection_result:
        print('The Input is an Attack Query!!')
    else:
        print('The Input is a Benign Query!!')