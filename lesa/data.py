import json
from pathlib import Path


def load_annotations(path):
    videos = json.loads(Path(path).read_text())['videos']
    expressions, actions = {}, {}
    for video_id, video in videos.items():
        expressions[video_id] = {
            'frames': [f'{i:05d}' for i in range(video['frame_count'])],
            'expressions': {
                exp_id: {'exp': exp['expression'], 'type': exp['type']}
                for exp_id, exp in video['expressions'].items()
            },
        }
        actions[video_id] = {
            exp_id: {
                'analysis': exp['analysis'],
                'feedback': exp.get('feedback'),
                'actions': [
                    {
                        'frame': str(action['start_frame']),
                        'cot': action.get('cot'),
                        'category': action.get('category'),
                        'end_frame_exclusive': str(action['end_frame_exclusive']),
                        'action': ([action['action']] if isinstance(action['action'], str)
                                   else action['action']),
                    }
                    for action in exp['actions']
                ],
            }
            for exp_id, exp in video['expressions'].items()
        }
    return expressions, actions


def load_masks(path):
    videos = json.loads(Path(path).read_text())['videos']
    return {video_id: {'1': video['frames']} for video_id, video in videos.items()}
