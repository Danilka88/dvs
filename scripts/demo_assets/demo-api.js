/* Песочница: перехват /api/* и вымышленные данные. Никакой сети, LLM и БД. */
(() => {
  const D = window.DEMO_DATA || {};
  const state = {
    vehicles: JSON.parse(JSON.stringify(D.vehicles || [])),
    diagnoses: JSON.parse(JSON.stringify(D.diagnoses || {})),
    requests: [],
    feedback: [],
    station: JSON.parse(JSON.stringify(D.station || {})),
    calls: JSON.parse(JSON.stringify(D.calls || [])),
  };

  const clone = v => JSON.parse(JSON.stringify(v));
  const reply = (body, status = 200) => new Response(JSON.stringify(body), {
    status, headers: {'Content-Type': 'application/json'}
  });
  const fail = (status, message, code = '') => reply({detail: {message, code}}, status);
  const findVehicle = id => state.vehicles.find(v => v.id === id);
  const findDiagnosis = id => Object.values(state.diagnoses).find(d => d.id === id);
  const diagnosisFor = v => {
    if (v && v.diagnosis_id && state.diagnoses[v.diagnosis_id]) return state.diagnoses[v.diagnosis_id];
    return Object.values(state.diagnoses).find(d => d.vehicle_id === (v && v.id));
  };
  const sessionFor = v => (v.sessions || [])[0] || null;

  function workflowFor(v, diag) {
    if (!v || !diag || !diag.blocks) {
      return {current: 'none', completed: 0, required: 0, status: 'none', steps: []};
    }
    const status = diag.status || (sessionFor(v) || {}).status || 'anomaly';
    if (status === 'check_failed') {
      return {current: 'none', completed: 0, required: 0, status, steps: []};
    }
    const checklist = diag.blocks.checklist || [];
    const total = checklist.length;
    const done = checklist.filter(c => c.done || c.result).length;
    const checksDone = total === 0 || done >= total;
    const sent = state.requests.some(r => r.diagnosis_id === diag.id && r.status === 'sent');
    const fed = state.feedback.some(f => f.diagnosis_id === diag.id);
    const steps = [
      {id: 'checks', title: 'Проверки', state: checksDone ? 'done' : 'active',
       done, total, optional: false, reason: '', note: total ? '' : 'в руководстве нет процедур'},
      {id: 'clarify', title: 'Уточнения', state: checksDone ? 'available' : 'locked',
       optional: true, reason: checksDone ? '' : `сначала завершите проверки: ${done} из ${total}`,
       note: 'можно пропустить'},
      {id: 'request', title: 'Заявка',
       state: status !== 'anomaly' ? 'locked' : !checksDone ? 'locked' : sent ? 'done' : 'active',
       optional: false,
       reason: status !== 'anomaly' ? 'заявка формируется только по отклонению'
         : !checksDone ? `сначала завершите проверки: ${done} из ${total}` : ''},
      {id: 'feedback', title: 'Обратная связь',
       state: !sent ? 'locked' : fed ? 'done' : 'active', optional: false,
       reason: sent ? '' : 'сначала отправьте заявку'},
    ];
    const required = steps.filter(s => !s.optional);
    return {
      current: (required.find(s => s.state !== 'done') || {}).id || 'done',
      completed: required.filter(s => s.state === 'done').length,
      required: required.length, status, session_id: (sessionFor(v) || {}).session_id, steps,
    };
  }

  function lastDiagnosis(v) {
    const diag = diagnosisFor(v);
    const s = sessionFor(v);
    if (!s) return null;
    const d = diag && diag.blocks ? diag.blocks.diagnosis || {} : {};
    const lead = d.lead || (s.status === 'normal' ? 'Значимых отклонений не обнаружено.'
      : s.status === 'check_failed' ? 'Сбой проверки: запись непригодна.'
      : s.anomaly_title || 'Отклонение');
    return {
      id: diag ? diag.id : `diag-${v.id}`, lead, risk: d.risk || (s.status === 'normal' ? 'low' : 'medium'),
      status: s.status, session_id: s.session_id, anomaly_type: s.anomaly_type,
      anomaly_title: s.anomaly_title, score: s.anomaly_score, confidence: s.confidence,
      updated_at: s.checked_at,
    };
  }

  function vehiclePayload(v) {
    const diag = diagnosisFor(v);
    return {
      ...clone(v), sessions: clone(v.sessions || []), documents: clone(v.documents || []),
      tickets: [], inspection_request: v.inspection_request || null,
      workflow: workflowFor(v, diag), last_diagnosis: lastDiagnosis(v),
    };
  }

  function fleetItem(v) {
    return {
      id: v.id, name: v.name, plate: v.plate, engine: v.engine, garage_no: v.garage_no,
      make: v.make, model: v.model, fuel: v.fuel, is_demo: 1,
      last_diagnosis: lastDiagnosis(v), inspection_request: v.inspection_request || null,
    };
  }

  function summary() {
    const counts = {normal: 0, anomaly: 0, check_failed: 0, no_session: 0};
    const priority = [];
    state.vehicles.forEach(v => {
      const s = sessionFor(v);
      if (!s) { counts.no_session += 1; return; }
      counts[s.status] = (counts[s.status] || 0) + 1;
      if (s.status === 'anomaly') priority.push({
        vehicle_id: v.id, name: v.name, plate: v.plate, engine: v.engine,
        session_id: s.session_id, score: s.anomaly_score, confidence: s.confidence,
        type: s.anomaly_type, title: s.anomaly_title, checked_at: s.checked_at,
      });
    });
    priority.sort((a, b) => ((b.score || 0) * (b.confidence || 0)) - ((a.score || 0) * (a.confidence || 0)));
    return {counts, priority: priority.slice(0, 20), tickets: state.requests.filter(r => r.status === 'sent').length};
  }

  function source(sid) {
    return (D.sources || {})[sid] || null;
  }

  function sourceChunks(sid, page) {
    const s = source(sid);
    if (!s) return [];
    const p = (s.pages || []).find(x => Number(x.page) === Number(page));
    if (!p) return [];
    return [{
      chunk_id: `${sid}-p${String(page).padStart(4, '0')}-00`, manual_id: sid,
      manual: s.designation || s.title, title: s.title, pdf_page: Number(page),
      text: p.text, scope: 'model', source_id: sid,
    }];
  }

  function sourceOutline(sid) {
    const s = source(sid);
    if (!s) return null;
    return {
      source_id: sid, title: s.title,
      pages: (s.pages || []).map(p => ({page: p.page, section: p.section})),
      total: (s.pages || []).length, page_count: s.page_count || (s.pages || []).length,
      text_pages: (s.pages || []).length, has_images: true,
    };
  }

  function docsFor(vehicleId) {
    if (vehicleId) {
      const v = findVehicle(vehicleId);
      return v ? clone(v.documents || []) : [];
    }
    return (D.manuals || []).map(m => ({
      id: m.id, source_id: m.id, title: m.title, kind: 'руководство',
      pages: m.pages, scope: `model:${m.engine}`, lang: 'RU', status: 'в индексе',
      translated: 0, vehicle_id: '',
    }));
  }

  function econSummary() {
    const calls = state.calls;
    const byStep = {}, byVehicle = {};
    let input = 0, output = 0, cost = 0, saved = 0;
    calls.forEach(c => {
      input += Number(c.input_tokens || 0); output += Number(c.output_tokens || 0);
      cost += Number(c.cost_rub || 0); saved += Number(c.saved_rub || 0);
      const st = byStep[c.step] || (byStep[c.step] = {calls: 0, cost_rub: 0, ms: 0, tokens: 0});
      st.calls += 1; st.cost_rub += Number(c.cost_rub || 0); st.ms += Number(c.latency_ms || 0);
      st.tokens += Number(c.input_tokens || 0) + Number(c.output_tokens || 0);
      if (c.vehicle_id) {
        const vb = byVehicle[c.vehicle_id] || (byVehicle[c.vehicle_id] = {calls: 0, cost_rub: 0, tokens: 0, last_ts: ''});
        vb.calls += 1; vb.cost_rub += Number(c.cost_rub || 0);
        vb.tokens += Number(c.input_tokens || 0) + Number(c.output_tokens || 0);
        vb.last_ts = c.ts || '';
      }
    });
    Object.values(byStep).forEach(x => { x.cost_rub = Math.round(x.cost_rub * 1000000) / 1000000; });
    Object.values(byVehicle).forEach(x => { x.cost_rub = Math.round(x.cost_rub * 1000000) / 1000000; });
    return {calls: calls.length, input_tokens: input, output_tokens: output,
      cost_rub: Math.round(cost * 1000000) / 1000000,
      saved_rub: Math.round(saved * 1000000) / 1000000, by_step: byStep, by_vehicle: byVehicle};
  }

  function faultRows(params) {
    let rows = (D.fault_codes || []).slice();
    const spn = params.get('spn'), fmi = params.get('fmi');
    if (spn !== null && spn !== '') rows = rows.filter(r => String(r.spn) === String(spn));
    if (fmi !== null && fmi !== '') rows = rows.filter(r => String(r.fmi) === String(fmi));
    const vehicleId = params.get('vehicle_id') || '';
    const v = vehicleId ? findVehicle(vehicleId) : null;
    return rows.map(r => {
      const engines = (r.engines || '').split(';').filter(Boolean);
      const vinOk = v && r.vin_prefixes && v.vin ? r.vin_prefixes.split(';').some(p => v.vin.toUpperCase().startsWith(p.toUpperCase())) : null;
      const engineOk = v && engines.length ? engines.some(e => e.toLowerCase() === String(v.engine || '').toLowerCase()) : null;
      let applicability = 'catalog';
      if (v) applicability = engineOk === false ? 'engine_mismatch'
        : vinOk === false ? 'vin_mismatch' : (engineOk || vinOk) ? 'confirmed' : 'unknown';
      return {...r, engines, vin_prefixes: (r.vin_prefixes || '').split(';').filter(Boolean),
        actions: (r.actions || '').split(';').filter(Boolean),
        applicability, engine_match: engineOk, vin_match: vinOk};
    }).filter(r => r.applicability !== 'engine_mismatch');
  }

  function handle(url, init) {
    const u = new URL(url, location.origin);
    const p = decodeURIComponent(u.pathname);
    const method = String((init && init.method) || 'GET').toUpperCase();
    let body = {};
    try { body = init && init.body ? JSON.parse(init.body) : {}; } catch (e) { body = {}; }

    if (method === 'GET' && p === '/api/capabilities') {
      return reply({mode: 'demo', llm_model: null, ollama: false, items: [
        {key: 'llm', title: 'Диагноз и объяснение', status: 'off', reason: 'песочница: вымышленные данные', consequence: ''},
        {key: 'bm25', title: 'Поиск по руководствам', status: 'on', reason: '', consequence: 'демо-индекс'},
        {key: 'vector', title: 'Векторный поиск', status: 'off', reason: 'песочница', consequence: ''},
        {key: 'ocr', title: 'Распознавание сканов', status: 'off', reason: 'песочница', consequence: ''},
        {key: 'vision', title: 'Разбор фото', status: 'off', reason: 'песочница', consequence: ''},
        {key: 'translate', title: 'Перевод', status: 'off', reason: 'песочница', consequence: ''},
        {key: 'voice', title: 'Голосовой ввод', status: 'on', reason: 'браузерный', consequence: ''},
      ]});
    }
    if (method === 'GET' && p === '/api/vehicles') {
      const items = state.vehicles.map(fleetItem);
      const attention = items.filter(i => i.last_diagnosis && (['high', 'medium'].includes(i.last_diagnosis.risk) || i.last_diagnosis.status === 'check_failed')).length;
      return reply({items, total: items.length, attention, sent_today: 0});
    }
    if (method === 'POST' && p === '/api/vehicles') {
      const id = body.id || `DEMO-${String(state.vehicles.length + 1).padStart(3, '0')}`;
      if (!body.name) return fail(400, 'поле name обязательно');
      let v = findVehicle(id);
      if (!v) {
        v = {id, name: body.name, plate: body.plate || '', engine: body.engine || 'DEMO-2.0',
          garage_no: body.garage_no || '', make: body.make || 'Демо-Тех', model: body.model || 'Песочница',
          fuel: body.fuel || 'дизель', is_demo: 1, sessions: [], documents: [],
          inspection_request: null};
        state.vehicles.push(v);
      } else Object.assign(v, body);
      return reply({id, updated: false});
    }
    let m;
    if (method === 'GET' && (m = p.match(/^\/api\/vehicles\/([^/]+)$/))) {
      const v = findVehicle(m[1]);
      return v ? reply(vehiclePayload(v)) : fail(404, 'vehicle not found');
    }
    if (method === 'POST' && (m = p.match(/^\/api\/vehicles\/([^/]+)\/inspection-requests$/))) {
      const v = findVehicle(m[1]);
      if (!v) return fail(404, 'vehicle not found');
      if ((v.sessions || []).length) return fail(409, 'у машины уже есть запись', 'session_exists');
      if (!v.inspection_request) {
        v.inspection_request = {id: `irq-${Date.now()}`, status: 'pending',
          created_at: new Date().toISOString()};
      }
      return reply({request_id: v.inspection_request.id, status: 'pending',
        created_at: v.inspection_request.created_at, created: true});
    }
    if (method === 'POST' && p === '/api/inspections/run') {
      const v = findVehicle(body.vehicle_id);
      if (!v) return fail(404, 'vehicle not found');
      const s = sessionFor(v);
      if (!s) return fail(409, 'У этой машины нет записи акустической диагностики', 'no_session');
      if (s.status === 'check_failed') return fail(409, 'Запись непригодна: нужна новая проверка', 'check_failed');
      const diag = diagnosisFor(v);
      if (!diag) return fail(503, 'Нет демо-диагноза', 'diagnosis_failed');
      return reply({diagnosis_id: diag.id, inspection_id: `demo-${s.session_id}`,
        session_id: s.session_id, status: s.status, reused: true, updated: false, duration_ms: 120,
        checks: (diag.blocks.checklist || []).length, blocks: clone(diag.blocks),
        workflow: workflowFor(v, diag)});
    }
    if (method === 'GET' && (m = p.match(/^\/api\/vehicles\/([^/]+)\/diagnosis$/))) {
      const v = findVehicle(m[1]);
      const diag = diagnosisFor(v);
      return diag ? reply({diagnosis_id: diag.id, vehicle_id: v.id, blocks: clone(diag.blocks)}) : fail(404, 'diagnosis not found');
    }
    if (method === 'GET' && (m = p.match(/^\/api\/diagnosis\/([^/]+)$/))) {
      const diag = findDiagnosis(m[1]);
      if (!diag) return fail(404, 'diagnosis not found');
      const v = findVehicle(diag.vehicle_id);
      return reply({diagnosis_id: diag.id, vehicle_id: diag.vehicle_id,
        blocks: {...clone(diag.blocks), workflow: workflowFor(v, diag)}});
    }
    if (method === 'POST' && (m = p.match(/^\/api\/diagnosis\/([^/]+)\/checks$/))) {
      const diag = findDiagnosis(m[1]);
      if (!diag) return fail(404, 'diagnosis not found');
      const item = (diag.blocks.checklist || []).find(c => c.action === body.action);
      if (!item) return fail(404, 'checklist item not found');
      item.done = !!body.done; item.result = body.result || ''; item.comment = body.comment || '';
      item.author = 'Мастер'; item.reported_at = new Date().toISOString();
      const v = findVehicle(diag.vehicle_id);
      return reply({ok: true, diagnosis_id: diag.id, action: body.action,
        done: item.done, comment: item.comment, result: item.result, author: item.author,
        workflow: workflowFor(v, diag)});
    }
    if (method === 'POST' && (m = p.match(/^\/api\/diagnosis\/([^/]+)\/checks\/add$/))) {
      const diag = findDiagnosis(m[1]);
      if (!diag) return fail(404, 'diagnosis not found');
      const action = (body.action || '').trim();
      if (!action) return fail(400, 'пустой текст проверки');
      let item = (diag.blocks.checklist || []).find(c => c.action === action);
      let added = false;
      if (!item) {
        item = {action, full: action, detail: body.detail || '', norm: '', numbers: [],
          source: body.source || 'Демо-руководство', scope: 'model', source_id: body.source_id || 'demo2-re',
          page: body.page || 1, minutes: 5, verified: null};
        diag.blocks.checklist = [...(diag.blocks.checklist || []), item]; added = true;
      }
      const v = findVehicle(diag.vehicle_id);
      return reply({ok: true, added, blocks: clone(diag.blocks), workflow: workflowFor(v, diag)});
    }
    if (method === 'POST' && p === '/api/requests') {
      const diag = findDiagnosis(body.diagnosis_id);
      if (!diag) return fail(404, 'diagnosis not found');
      const v = findVehicle(diag.vehicle_id);
      const req = {id: `req-${state.requests.length + 1}`, vehicle_id: diag.vehicle_id,
        diagnosis_id: diag.id, status: 'draft',
        payload: {vehicle: `${v.name} · ${v.plate}`, conclusion: diag.blocks.diagnosis.lead,
          defect: diag.blocks.diagnosis.lead, references: (diag.blocks.citations || []).map(c => ({manual: c.source, pdf_page: c.pdf_page}))}};
      state.requests.push(req);
      return reply({id: req.id, status: 'draft', payload: req.payload});
    }
    if (method === 'POST' && (m = p.match(/^\/api\/requests\/([^/]+)\/send$/))) {
      const req = state.requests.find(r => r.id === m[1]);
      if (!req) return fail(404, 'request not found');
      req.status = 'sent'; req.number = `DEMO-TKT-${String(state.requests.filter(r => r.status === 'sent').length).padStart(4, '0')}`;
      return reply({number: req.number, system: '1С:ТОиР · песочница'});
    }
    if (method === 'GET' && p === '/api/requests') return reply({items: state.requests});
    if (method === 'POST' && p === '/api/feedback') {
      state.feedback.push({...body, id: `fb-${state.feedback.length + 1}`});
      return reply({id: `fb-${state.feedback.length}`, saved: true, added_to_model_clone: !!body.confirmed});
    }
    if (method === 'POST' && p === '/api/chat') {
      const v = findVehicle(body.vehicle_id) || {};
      const diag = diagnosisFor(v);
      const checks = (diag && diag.blocks.checklist) || [];
      const first = checks[0] ? checks[0].action : 'проверить двигатель';
      const cites = ((diag && diag.blocks.citations) || []).slice(0, 2).map(c => ({
        source_id: c.source_id, manual: c.source, title: c.section, page: c.pdf_page
      }));
      return reply({reply: {text: `**Песочница · демо-ответ**\n\nПо этой машине в демо-данных записано: ${first}. Это статичный ответ без модели и без внешних запросов.\n\nСоздать заявку?`,
        source: 'demo', citations: cites, validation: {numbers_ok: true, unsupported_numbers: [], pages_in_answer: [], warning: ''},
        tools: [], refused: false}});
    }
    if (method === 'GET' && (m = p.match(/^\/api\/chat\/([^/]+)$/))) return reply({items: []});
    if (method === 'GET' && (m = p.match(/^\/api\/sources\/([^/]+)$/))) {
      const sid = m[1]; const outline = sourceOutline(sid);
      return outline ? reply(outline) : fail(404, 'source not found');
    }
    if (method === 'GET' && (m = p.match(/^\/api\/sources\/(.+)\/pages\/(\d+)$/))) {
      const sid = m[1], page = Number(m[2]); const s = source(sid);
      if (!s || page < 1 || page > (s.page_count || 0)) return fail(404, 'page not found');
      const chunks = sourceChunks(sid, page);
      return reply({source_id: sid, page, chunks, page_count: s.page_count,
        text_available: chunks.length > 0,
        image: {full: `demo-pages/${encodeURIComponent(sid)}-${page}.svg`,
          thumb: `demo-pages/${encodeURIComponent(sid)}-${page}.svg`}});
    }
    if (method === 'GET' && (m = p.match(/^\/api\/sources\/(.+)\/pages\/(\d+)\/image$/))) {
      return new Response('<svg xmlns="http://www.w3.org/2000/svg" width="900" height="1200"><rect width="100%" height="100%" fill="#fff"/><text x="40" y="80" font-size="28">Песочница · демо-страница</text></svg>', {headers: {'Content-Type': 'image/svg+xml'}});
    }
    if (method === 'GET' && p === '/api/documents') return reply({items: docsFor(u.searchParams.get('vehicle_id') || '')});
    if (method === 'POST' && (m = p.match(/^\/api\/vehicles\/([^/]+)\/documents$/))) {
      const v = findVehicle(m[1]); if (!v) return fail(404, 'vehicle not found');
      const doc = {id: `doc-${Date.now()}`, source_id: 'demo-act-1', title: 'Демо-акт ТО', kind: 'акт', pages: 2,
        scope: `vehicle:${v.id}`, lang: 'RU', status: 'в индексе', translated: 0, vehicle_id: v.id};
      v.documents = [...(v.documents || []), doc];
      return reply({document_id: doc.id, source_id: doc.source_id, pages: 2, chunks: 2, status: 'в индексе'});
    }
    if (method === 'DELETE' && (m = p.match(/^\/api\/vehicles\/([^/]+)\/documents\/([^/]+)$/))) {
      const v = findVehicle(m[1]); if (v) v.documents = (v.documents || []).filter(d => d.id !== m[2]);
      return reply({deleted: true, document_id: m[2], source_id: 'demo-act-1', chunks_removed: 2});
    }
    if (method === 'GET' && p === '/api/chief') return reply(summary());
    if (method === 'GET' && p === '/api/v6/summary') return reply(summary());
    if (method === 'GET' && p === '/api/knowledge') {
      return reply({stats: {chunks: 60, manuals: 3, pages: 30, empty_pages: 0},
        manuals: (D.manuals || []).map(m => ({...m, chunks: 20})),
        by_engine: (D.manuals || []).reduce((a, m) => { (a[m.engine] = a[m.engine] || []).push(m.title); return a; }, {})});
    }
    if (method === 'GET' && p === '/api/economics') return reply(econSummary());
    if (method === 'GET' && p === '/api/economics/calls') return reply({items: state.calls});
    if (method === 'GET' && p === '/api/station/status') return reply({...state.station, commands: D.station.commands});
    if (method === 'POST' && p === '/api/station/sync') {
      state.station.sync = state.station.sync || {count: 0, last_sync: ''};
      state.station.sync.count += 1; state.station.sync.last_sync = new Date().toISOString();
      return reply({...state.station, commands: D.station.commands, steps: [
        {label: 'Проверка устройства', status: 'ok', ms: 10},
        {label: 'Проверка аккаунта', status: 'ok', ms: 7},
        {label: 'Проверка навыка', status: 'ok', ms: 12}]});
    }
    if (method === 'POST' && p === '/api/station/commands') {
      state.station.metrics = state.station.metrics || {commands_total: 0, checks: 0};
      state.station.metrics.commands_total += 1;
      if (body.id === 'check_vehicle') state.station.metrics.checks += 1;
      return reply({...state.station, commands: D.station.commands});
    }
    if (method === 'GET' && p === '/api/fault-codes') return reply({items: faultRows(u.searchParams), total: faultRows(u.searchParams).length, catalog: (D.fault_codes || []).length, vehicle_id: u.searchParams.get('vehicle_id') || ''});
    if (method === 'GET' && p === '/api/demo/scenarios') return reply({items: [{id: 'demo', title: 'Песочница', seconds: 60, text: 'Все экраны на вымышленных данных'}]});
    if (method === 'POST' && p === '/api/demo/run') return handle('/api/inspections/run', {method: 'POST', body: JSON.stringify(body)});
    if (method === 'POST' && p === '/api/photo') return reply({ok: true, source: 'demo', analyzed: false, description: 'Песочница: фото не анализируется.'});
    if (method === 'POST' && p === '/api/auth/login') return reply({ok: true, user: body.login || 'demo', role: 'mechanic', mode: 'demo', verified: false, note: 'песочница'});
    return fail(404, `В песочнице нет маршрута ${method} ${p}`);
  }

  const nativeFetch = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const url = typeof input === 'string' ? input : (input && input.url) || '';
    if (url.startsWith('/api/') || url.startsWith('/mock/')) {
      try { return Promise.resolve(handle(url, init || {})); }
      catch (e) { return Promise.resolve(fail(500, String(e))); }
    }
    return nativeFetch(input, init);
  };
  window.DEMO_SANDBOX = {state};
})();
