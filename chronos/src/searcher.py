import os
import json
import requests
import concurrent.futures
import logging
from typing import Dict, List

from config import PORT_RAG, HOST

BING_SEARCH_KEY =  "YOUR_API_KEY"

def search(query_list: List[str], n_max_doc: int = 20, search_engine: str = 'bing', freshness: str = '') -> List[Dict[str, str]]:
    doc_lists = []
    if search_engine == 'bing':
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(search_single, query, search_engine, freshness) for query in query_list]
            for future in concurrent.futures.as_completed(futures):
                try:
                    doc_lists.append(future.result())
                except:
                    pass
    elif any(dataset in search_engine for dataset in ("t17", "entities", "crisis")):
        _, domain = search_engine.split(' ')
        doc_lists = rag_request(domain=domain, queries=query_list, freshness=freshness)
    else:
        raise ValueError(f'Unsupported Search Engine: {search_engine}')
    doc_list = _rearrange_and_dedup([d for d in doc_lists if d])
    return doc_list[:n_max_doc]


def search_single(query: str, search_engine: str, freshness: str = '') -> List[Dict[str, str]]:
    try:
        if search_engine == 'bing':
            search_results = bing_request(query, freshness=freshness)
            return bing_format_results(search_results)
        else:
            raise ValueError(f'Unsupported Search Engine: {search_engine}')
    except Exception as e:
        logging.error(f'Search failed: {str(e)}')
        raise ValueError(f'Search failed: {str(e)}')

def rag_request(domain: str, queries: list[str], count: int = 50, freshness: str = '') -> List[List[Dict[str, str]]]:
    endpoint = f"http://{HOST}:{PORT_RAG}/queries"
    payload = {'queries': queries, 'k': count, 'domain': domain}
    for attempt in range(5):
        results = []
        try:
            response = requests.post(endpoint, json=payload, headers={'Content-Type': 'application/json'}, timeout=360)
            response.raise_for_status()
            data = response.json()
            all_answers = data.get("answers", [])
            all_metadatas = data.get("metadata", [])

            # multiple queries are proceessed in one request as a batch
            for query_idx in range(len(queries)):
                answers_for_query = all_answers[query_idx]
                metadatas_for_query = all_metadatas[query_idx]
                # each query has multiple answers + metadata (retrieved documents)
                formatted_results = [
                    {
                        'id': str(i + 1),
                        'title': str(metadatas_for_query[i].get('title', '')),
                        'content': str(answers_for_query[i]),
                        'url': "",
                        'timestamp': str(metadatas_for_query[i].get('date', ''))[:10]
                    }
                    for i in range(len(answers_for_query))
                ]
                results.append(formatted_results)
            return results
        except requests.exceptions.HTTPError as http_err:
            print(f"Attempt {attempt}: HTTP error occurred: {http_err}")
        except requests.RequestException as e:
            print(f"Attempt {attempt}: Request error, please check: {e}")
        except Exception as err:
            print(f"Attempt {attempt}: An error occurred: {err}")

    return []

def bing_request(query: str, count: int = 50, freshness: str = '') -> List[Dict[str, str]]:
    endpoint = "https://api.bing.microsoft.com/v7.0/search"
    headers = {'Ocp-Apim-Subscription-Key': BING_SEARCH_KEY}
    params = {'q': query, 'count': count, 'responseFilter': 'Webpages'}
    try:
        response = requests.get(endpoint, headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        web_pages = data.get('webPages', {}).get('value', [])
        return web_pages

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err}")  
    except Exception as err:
        print(f"An error occurred: {err}")  

    return []


def bing_format_results(search_results: List[Dict[str, str]]):
    formatted_results = [
        {
            'id': str(rank + 1),
            'title': str(res.get('name', '')),
            'snippet': str(res.get('snippet', '')),
            'url': str(res.get('url', '')),
            'timestamp': str(res.get('dateLastCrawled', ''))[:10]
        }
        for rank, res in enumerate(search_results)
    ]
    return formatted_results


def _rearrange_and_dedup(doc_lists: List[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    doc_list = []
    snippet_set = set()
    # print([len(i) for i in doc_lists])
    for i in range(50):
        for ds in doc_lists:
            if i < len(ds):
                if 'snippet' in ds[i]:
                    signature = ds[i]['snippet'].replace(' ', '')[:200]
                else:
                    signature = ds[i]['content'].replace(' ', '')[:200]
                if signature not in snippet_set:
                    doc_list.append(ds[i])
                    snippet_set.add(signature)
    return doc_list


if __name__ == '__main__':
    queries = ["egypt crisis timeline"]
    from pprint import pprint
    pprint(search(queries, search_engine='bing', n_max_doc=30))