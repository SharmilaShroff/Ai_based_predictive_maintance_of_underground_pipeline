from backend.main import app
from fastapi.testclient import TestClient

with TestClient(app) as client:
    res = client.get('/api/features/water')
    assert res.status_code == 200, res.text
    feat = res.json()
    print('Features water compulsory count:', len(feat['compulsory']), 'optional count:', len(feat['optional']))

    payload = {
        'location': {
            'road': 'MG Road',
            'area': 'Koramangala',
            'city': 'Bangalore',
            'pipeline_id': 'TEST-PIPE-001'
        },
        'sections': [
            {
                'section_number': 1,
                'sensor_id': 'Sensor 1',
                'parameters': {
                    'pressure': 5.8, 'flow_rate': 120.0, 'temperature': 18.0,
                    'pH': 7.3, 'pipe_age': 10.0, 'wall_thickness': 10.0,
                    'wall_thickness_loss': 0.4, 'soil_resistivity': 3800.0,
                    'soil_moisture': 14.0, 'chloride_content': 20.0,
                    'coating_condition': 'good'
                }
            },
            {
                'section_number': 2,
                'sensor_id': 'Sensor 2',
                'parameters': {
                    'pressure': 4.1, 'flow_rate': 85.0, 'temperature': 18.8,
                    'pH': 7.1, 'pipe_age': 14.0, 'wall_thickness': 10.0,
                    'wall_thickness_loss': 0.8, 'soil_resistivity': 2800.0,
                    'soil_moisture': 30.0, 'chloride_content': 25.0,
                    'coating_condition': 'fair'
                }
            },
            {
                'section_number': 3,
                'sensor_id': 'Sensor 3',
                'parameters': {
                    'pressure': 3.9, 'flow_rate': 84.5, 'temperature': 18.7,
                    'pH': 7.1, 'pipe_age': 14.0, 'wall_thickness': 10.0,
                    'wall_thickness_loss': 0.7, 'soil_resistivity': 2900.0,
                    'soil_moisture': 22.0, 'chloride_content': 25.0,
                    'coating_condition': 'good'
                }
            }
        ]
    }

    p_res = client.post('/predict/water', json=payload)
    assert p_res.status_code == 200, p_res.text
    pred_data = p_res.json()
    run_id = pred_data['pipe_run_id']
    print('Prediction result pipe_run_id:', run_id)
    print('Section 2 condition:', pred_data['sections'][1]['condition'],
          '| status_label:', pred_data['sections'][1]['status_label'],
          '| color:', pred_data['sections'][1]['status_color'])

    h_res = client.get('/api/history')
    assert h_res.status_code == 200, h_res.text
    hist = h_res.json()
    print('History count:', len(hist['history']))

    d_res = client.get(f'/api/history/{run_id}')
    assert d_res.status_code == 200, d_res.text
    det = d_res.json()
    print('Detail retrieved successfully for run_id:', det['pipe_run_id'], 'with', len(det['sections']), 'sections.')
    print('ALL BACKEND INTEGRATION TESTS PASSED!')
