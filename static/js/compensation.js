/* ============================================================
   交通事故赔偿智能预测系统 —— 前端交互逻辑
   ============================================================ */
(function () {
    'use strict';

    var state = {
        benchmarks: {},
        chart: null,
        lastResult: null,
    };

    var CAT_COLORS = {
        statutory: '#1d5fa8',
        evidence:  '#c8791b',
        elastic:   '#6b47b8'
    };

    // ---------- 工具 ----------
    function $(id) { return document.getElementById(id); }
    function num(el, def) {
        if (!el) return def || 0;
        var v = parseFloat(el.value);
        return isNaN(v) ? (def || 0) : v;
    }
    function fmt(n) {
        return (Number(n) || 0).toLocaleString('zh-CN', {
            minimumFractionDigits: 2, maximumFractionDigits: 2
        });
    }
    function toast(msg, isError) {
        var t = document.createElement('div');
        t.className = 'gov-toast' + (isError ? ' error' : '');
        t.textContent = msg;
        document.body.appendChild(t);
        setTimeout(function () {
            t.style.transition = 'opacity .3s';
            t.style.opacity = '0';
            setTimeout(function () { t.remove(); }, 300);
        }, 2600);
    }

    // ============================================================
    // 1. 基准参数
    // ============================================================
    function collectBenchmarks() {
        var b = {};
        document.querySelectorAll('.bench-input').forEach(function (el) {
            b[el.dataset.bench] = parseFloat(el.value) || 0;
        });
        return b;
    }
    function storeBenchmarks() {
        state.benchmarks = collectBenchmarks();
        try { sessionStorage.setItem('bench', JSON.stringify(state.benchmarks)); } catch (e) {}
    }
    function restoreBenchmarks() {
        try {
            var saved = JSON.parse(sessionStorage.getItem('bench') || 'null');
            if (saved) {
                document.querySelectorAll('.bench-input').forEach(function (el) {
                    if (saved[el.dataset.bench] !== undefined) el.value = saved[el.dataset.bench];
                });
            }
        } catch (e) {}
        state.benchmarks = collectBenchmarks();
    }

    // ============================================================
    // 2. 责任比例 & 保险
    // ============================================================
    function bindLiability() {
        var range = $('liability-range');
        var label = $('liability-label');
        function sync() {
            label.textContent = range.value + '%';
            document.querySelectorAll('.quick-liability button').forEach(function (b) {
                b.classList.toggle('active', Number(b.dataset.ratio) === Number(range.value));
            });
        }
        range.addEventListener('input', sync);
        document.querySelectorAll('.quick-liability button').forEach(function (b) {
            b.addEventListener('click', function () {
                range.value = b.dataset.ratio;
                sync();
            });
        });
        sync();
    }

    function insuranceCoverage() {
        var missing = $('legal-missing').checked;
        if (missing) return 'missing';
        var c = $('has-compulsory').checked;
        var m = $('has-commercial').checked;
        if (c && m) return 'both';
        if (c) return 'compulsory_only';
        if (m) return 'commercial_only';
        return 'none_or_unknown';
    }

    function bindInsurance() {
        var note = $('insurance-note');
        function sync() {
            if ($('legal-missing').checked) {
                note.textContent = '⚠ 已标记法律信息缺失：责任比例、伤残等级与保险特征将按缺失模式（四列 one-hot 全零）参与模型推理，不再进行交强险分摊测算。';
                note.style.color = '#b8791a';
                $('liability-range').disabled = true;
                $('injury-grade').disabled = true;
                $('has-compulsory').disabled = true;
                $('has-commercial').disabled = true;
            } else {
                var cov = insuranceCoverage();
                var map = {
                    both: '交强险 + 商业三者险，超出交强险限额部分由商业险承接。',
                    compulsory_only: '仅有交强险，超出限额部分由侵权人自行承担。',
                    commercial_only: '仅有商业三者险，无交强险。',
                    none_or_unknown: '明确无保险或保险情况不明，全部损失由侵权人承担。'
                };
                note.textContent = map[cov] || '';
                note.style.color = '';
                $('liability-range').disabled = false;
                $('injury-grade').disabled = false;
                $('has-compulsory').disabled = false;
                $('has-commercial').disabled = false;
            }
        }
        ['legal-missing', 'has-compulsory', 'has-commercial'].forEach(function (id) {
            $(id).addEventListener('change', sync);
        });
        sync();
    }

    // ============================================================
    // 3. 总额实时汇总
    // ============================================================
    function updateTotal() {
        var total = 0;
        ITEMS.forEach(function (it) {
            var el = $('item-' + it.key);
            if (el) total += num(el, 0);
        });
        $('total-claim-display').textContent = fmt(total) + ' 元';
        return total;
    }

    // ============================================================
    // 4. 证据面板展开
    // ============================================================
    function bindEvidencePanels() {
        ITEMS.filter(function (i) { return i.cat === 'evidence'; }).forEach(function (it) {
            var input = $('item-' + it.key);
            var panel = $('ev-' + it.key);
            if (!input || !panel) return;
            function sync() {
                if (num(input, 0) > 0) panel.classList.add('open');
                else panel.classList.remove('open');
            }
            input.addEventListener('input', sync);
            sync();
        });

        // 医疗费违规占比输入框的显隐
        var q2 = document.querySelectorAll('input[name="ev-medical-q2"]');
        var wrap = $('violation-wrap');
        if (q2 && wrap) {
            q2.forEach(function (r) {
                r.addEventListener('change', function () {
                    wrap.style.display = (r.value === 'yes' && r.checked) ? 'inline-flex' : 'none';
                });
            });
        }
    }

    function collectEvidence() {
        function radioVal(name, def) {
            var el = document.querySelector('input[name="' + name + '"]:checked');
            return el ? el.value : def;
        }
        var medicalYes = radioVal('ev-medical-q1', 'yes') === 'yes';
        var violationYes = radioVal('ev-medical-q2', 'no') === 'yes';
        var violationRatio = violationYes ? (num($('violation-ratio'), 10) / 100) : 0;

        return {
            medical: {
                has_receipt: medicalYes,
                violation_ratio: violationRatio
            },
            followup_treatment: {
                occurred_or_certain: radioVal('ev-followup', 'yes') === 'yes'
            },
            appraisal: {
                has_invoice: radioVal('ev-appraisal', 'yes') === 'yes'
            },
            property_loss: {
                voucher_level: radioVal('ev-property', 'full')
            }
        };
    }

    function collectEvidenceStrength() {
        var es = {};
        ITEMS.filter(function (i) { return i.cat === 'elastic'; }).forEach(function (it) {
            var el = $('es-' + it.key);
            es[it.key] = el ? el.value : 'full';
        });
        return es;
    }

    // ============================================================
    // 5. 法条自动测算
    // ============================================================
    function autoFillStatutory() {
        var victim = {
            age: num($('victim-age'), 40),
            hospital_days: num($('hospital-days'), 0),
            injury_grade: parseFloat($('injury-grade').value) || 0,
            is_death: $('is-death').checked,
            dependents: {
                count: num($('dep-count'), 0),
                years: num($('dep-years'), 0)
            }
        };
        fetch(API.statutory, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ victim: victim, benchmarks: state.benchmarks })
        })
        .then(function (r) { return r.json(); })
        .then(function (data) {
            if (!data.success) { toast(data.error || '测算失败', true); return; }
            var st = data.statutory;
            var filled = 0;
            Object.keys(st).forEach(function (key) {
                var el = $('item-' + key);
                var note = $('stat-note-' + key);
                if (!el) return;
                var amt = st[key].amount;
                if (amt > 0) {
                    el.value = amt.toFixed(2);
                    filled++;
                } else {
                    if (key === 'death_comp' || key === 'funeral' || key === 'disability_comp') {
                        el.value = '0';
                    }
                }
                if (note) {
                    note.innerHTML = amt > 0
                        ? '<span class="formula">' + st[key].formula + '</span> · ' + st[key].basis
                        : st[key].basis;
                }
            });
            updateTotal();
            toast('已按法条公式填入 ' + filled + ' 项法定标准额');
        })
        .catch(function (e) {
            console.error(e);
            toast('测算请求失败', true);
        });
    }

    // ============================================================
    // 6. 组装请求 & 提交研判
    // ============================================================
    function buildPayload() {
        var claim = {};
        ITEMS.forEach(function (it) {
            claim[it.key] = num($('item-' + it.key), 0);
        });

        return {
            claim_amounts: claim,
            liability_ratio: num($('liability-range'), 0) / 100,
            accident_type: $('accident-type').value,
            has_compulsory_insurance: $('has-compulsory').checked ? 1 : 0,
            has_commercial_insurance: $('has-commercial').checked ? 1 : 0,
            insurance_coverage: insuranceCoverage(),
            legal_info_missing: $('legal-missing').checked,
            age: num($('victim-age'), 40),
            hospital_days: num($('hospital-days'), 0),
            injury_grade: parseFloat($('injury-grade').value) || 0,
            is_death: $('is-death').checked,
            dependents: {
                count: num($('dep-count'), 0),
                years: num($('dep-years'), 0)
            },
            evidence: collectEvidence(),
            evidence_strength: collectEvidenceStrength(),
            benchmarks: state.benchmarks
        };
    }

    function runPrediction() {
        var total = updateTotal();
        if (total <= 0) {
            toast('请至少填写一项赔偿项目的主张金额', true);
            return;
        }

        var btn = $('btn-predict');
        btn.disabled = true;
        btn.innerHTML = '<span class="btn-predict-icon">◌</span> 研判中…';
        $('dash-placeholder').style.display = 'none';
        $('dash-content').style.display = 'block';
        $('loading').style.display = 'flex';

        fetch(API.predict, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(buildPayload())
        })
        .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, data: d }; }); })
        .then(function (res) {
            if (!res.ok || !res.data.success) {
                throw new Error(res.data.error || ('HTTP ' + res.ok));
            }
            state.lastResult = res.data;
            renderDashboard(res.data);
            toast('研判完成');
        })
        .catch(function (err) {
            console.error(err);
            toast('研判失败：' + err.message, true);
            if (!state.lastResult) {
                $('dash-placeholder').style.display = 'block';
                $('dash-content').style.display = 'none';
            }
        })
        .finally(function () {
            btn.disabled = false;
            btn.innerHTML = '<span class="btn-predict-icon">◈</span> 开始智能研判';
            $('loading').style.display = 'none';
        });
    }

    // ============================================================
    // 7. 渲染看板
    // ============================================================
    function renderDashboard(d) {
        // --- 指标卡 ---
        $('m-claim').textContent = fmt(d.total_claim);
        $('m-award').textContent = fmt(d.total_award);
        $('m-rate').textContent = (d.hybrid_support_rate * 100).toFixed(1) + '%';
        $('m-model').textContent = (d.model_support_rate * 100).toFixed(1) + '%';
        $('m-band').textContent =
            (d.model_band[0] * 100).toFixed(0) + '% ~ ' + (d.model_band[1] * 100).toFixed(0) + '%';

        // --- 分流 ---
        var routeCard = document.querySelector('.metric-route');
        $('m-route').textContent = d.routing.tag;
        $('m-route-reason').textContent = d.routing.reason;
        routeCard.classList.toggle('fine', d.routing.tag.indexOf('精细') >= 0);

        // --- 图表 ---
        renderChart(d.items);

        // --- 交强险 ---
        renderInsurance(d.insurance);

        // --- 明细表 ---
        renderTable(d.items);

        $('metrics-note').textContent = (d.method_note || '') + ' · ' + (d.metrics_note || '');
        $('dash-content').style.display = 'block';
    }

    function renderChart(items) {
        var labels = items.map(function (i) {
            return i.name.length > 8 ? i.name.slice(0, 8) + '…' : i.name;
        });
        var claims = items.map(function (i) { return i.claim; });
        var awards = items.map(function (i) { return i.award; });

        var canvas = $('claimChart');
        if (!canvas || typeof Chart === 'undefined') return;
        if (state.chart) state.chart.destroy();

        state.chart = new Chart(canvas.getContext('2d'), {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: '原告主张',
                        data: claims,
                        backgroundColor: 'rgba(143,163,184,.42)',
                        borderColor: 'rgba(143,163,184,.8)',
                        borderWidth: 1,
                        borderRadius: 3,
                        barPercentage: 0.72,
                        categoryPercentage: 0.68
                    },
                    {
                        label: '预测判决',
                        data: awards,
                        backgroundColor: items.map(function (i) {
                            return CAT_COLORS[i.category] || '#1d5fa8';
                        }),
                        borderRadius: 3,
                        barPercentage: 0.72,
                        categoryPercentage: 0.68
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { boxWidth: 11, boxHeight: 11, font: { size: 11 }, color: '#5d7189' }
                    },
                    tooltip: {
                        callbacks: {
                            label: function (ctx) {
                                return ctx.dataset.label + '：' + fmt(ctx.parsed.y) + ' 元';
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        ticks: { font: { size: 9.5 }, color: '#7d93a9', maxRotation: 60, minRotation: 45 },
                        grid: { display: false }
                    },
                    y: {
                        beginAtZero: true,
                        ticks: {
                            font: { size: 10 }, color: '#8fa3b8',
                            callback: function (v) {
                                if (v >= 10000) return (v / 10000) + '万';
                                return v;
                            }
                        },
                        grid: { color: '#eef3f8' }
                    }
                }
            }
        });
    }

    function renderInsurance(ins) {
        var box = $('insurance-body');
        if (!ins || !ins.available) {
            box.innerHTML = '<p class="ins-note">' + ((ins && ins.note) || '无法测算') + '</p>';
            return;
        }
        var html = '';
        var labels = { medical: '医疗费用类', death: '死亡伤残类', property: '财产损失类' };
        ['medical', 'death', 'property'].forEach(function (k) {
            html += '<div class="ins-row"><span class="k">' + labels[k] + ' 核定损失</span>' +
                    '<span class="v">' + fmt(ins.subtotals[k]) + ' 元</span></div>';
            html += '<div class="ins-row"><span class="k">　└ 交强险赔付</span>' +
                    '<span class="v">' + fmt(ins.compulsory_detail[k]) + ' 元</span></div>';
        });
        html += '<div class="ins-row"><span class="k">交强险赔付合计</span><span class="v">' +
                fmt(ins.compulsory) + ' 元</span></div>';
        html += '<div class="ins-row"><span class="k">超出交强险限额部分</span><span class="v">' +
                fmt(ins.excess) + ' 元</span></div>';
        html += '<div class="ins-row"><span class="k">被告承担（责任比例 ' +
                (ins.defendant_share * 100).toFixed(0) + '%）</span><span class="v">' +
                fmt(ins.commercial_or_tort) + ' 元</span></div>';
        html += '<div class="ins-row highlight"><span class="k">最终实际获赔测算</span><span class="v">' +
                fmt(ins.plaintiff_recovery) + ' 元</span></div>';
        html += '<p class="ins-note">' + ins.note + '</p>';
        box.innerHTML = html;
    }

    function rateClass(r) {
        if (r >= 0.8) return 'rate-high';
        if (r >= 0.4) return 'rate-mid';
        return 'rate-low';
    }

    function renderTable(items) {
        var tbody = $('detail-tbody');
        var html = '';
        items.forEach(function (it) {
            var zero = it.award <= 0 && it.claim <= 0;
            var rateTxt = it.claim > 0 ? (it.support_rate * 100).toFixed(1) + '%' : '—';
            var rangeTxt = (it.award > 0 && it.range_high > it.range_low)
                ? '<span class="range-hint">区间 ' + fmt(it.range_low) + ' ~ ' + fmt(it.range_high) + '</span>'
                : '';
            html += '<tr class="' + (zero ? 'zero-row' : '') + '">' +
                '<td>' + it.name + '</td>' +
                '<td><span class="cat-pill ' + it.category + '">' + it.category_label + '</span></td>' +
                '<td class="num">' + fmt(it.claim) + '</td>' +
                '<td class="num rate-cell ' + rateClass(it.support_rate) + '">' + rateTxt + '</td>' +
                '<td class="num">' + fmt(it.award) + rangeTxt + '</td>' +
                '<td class="basis">' + (it.basis || '') + '</td>' +
                '</tr>';
        });
        tbody.innerHTML = html;
    }

    // ============================================================
    // 8. 典型案例
    // ============================================================
    function applyDemo(type) {
        fetch(API.demo + '?type=' + type)
            .then(function (r) { return r.json(); })
            .then(function (d) {
                if (!d.success) { toast(d.error || '加载失败', true); return; }
                var p = d.case.payload;

                // 金额
                ITEMS.forEach(function (it) {
                    var el = $('item-' + it.key);
                    if (el) el.value = (p.claim_amounts[it.key] || 0) || '';
                });

                // 基础
                $('accident-type').value = p.accident_type;
                $('liability-range').value = Math.round(p.liability_ratio * 100);
                $('liability-label').textContent = Math.round(p.liability_ratio * 100) + '%';
                document.querySelectorAll('.quick-liability button').forEach(function (b) {
                    b.classList.toggle('active', Number(b.dataset.ratio) === Math.round(p.liability_ratio * 100));
                });

                $('legal-missing').checked = !!p.legal_info_missing;
                $('has-compulsory').checked = !!p.has_compulsory_insurance;
                $('has-commercial').checked = !!p.has_commercial_insurance;
                $('victim-age').value = p.age;
                $('hospital-days').value = p.hospital_days;
                $('injury-grade').value = String(p.injury_grade);
                $('is-death').checked = !!p.is_death;
                $('dep-count').value = (p.dependents && p.dependents.count) || 0;
                $('dep-years').value = (p.dependents && p.dependents.years) || 0;

                // 证据答案
                var ev = p.evidence || {};
                function setRadio(name, val) {
                    var el = document.querySelector('input[name="' + name + '"][value="' + val + '"]');
                    if (el) el.checked = true;
                }
                if (ev.medical) {
                    setRadio('ev-medical-q1', ev.medical.has_receipt ? 'yes' : 'no');
                    var vr = (ev.medical.violation_ratio || 0) > 0;
                    setRadio('ev-medical-q2', vr ? 'yes' : 'no');
                    if ($('violation-ratio')) $('violation-ratio').value = Math.round((ev.medical.violation_ratio || 0) * 100);
                    if ($('violation-wrap')) $('violation-wrap').style.display = vr ? 'inline-flex' : 'none';
                }
                if (ev.followup_treatment) setRadio('ev-followup', ev.followup_treatment.occurred_or_certain ? 'yes' : 'no');
                if (ev.appraisal) setRadio('ev-appraisal', ev.appraisal.has_invoice ? 'yes' : 'no');
                if (ev.property_loss) setRadio('ev-property', ev.property_loss.voucher_level || 'full');

                // 证据强度
                var es = p.evidence_strength || {};
                ITEMS.filter(function (i) { return i.cat === 'elastic'; }).forEach(function (it) {
                    var el = $('es-' + it.key);
                    if (el) el.value = es[it.key] || 'full';
                });

                // 同步状态
                document.querySelectorAll('.evidence-row').forEach(function (row) {
                    var key = row.dataset.key;
                    var inp = $('item-' + key);
                    var panel = $('ev-' + key);
                    if (inp && panel) panel.classList.toggle('open', num(inp, 0) > 0);
                });
                ['legal-missing', 'has-compulsory', 'has-commercial'].forEach(function (id) {
                    $(id).dispatchEvent(new Event('change'));
                });

                updateTotal();
                toast('已载入案例：' + d.case.name);
            })
            .catch(function (e) {
                console.error(e);
                toast('案例加载失败', true);
            });
    }

    // ============================================================
    // 9. 初始化
    // ============================================================
    function init() {
        restoreBenchmarks();
        bindLiability();
        bindInsurance();
        bindEvidencePanels();

        ITEMS.forEach(function (it) {
            var el = $('item-' + it.key);
            if (el) el.addEventListener('input', updateTotal);
        });
        updateTotal();

        $('btn-auto-statutory').addEventListener('click', autoFillStatutory);
        $('btn-predict').addEventListener('click', runPrediction);

        $('btn-apply-bench').addEventListener('click', function () {
            storeBenchmarks();
            toast('法定基准参数已更新');
        });
        $('btn-reset-bench').addEventListener('click', function () {
            sessionStorage.removeItem('bench');
            location.reload();
        });

        document.querySelectorAll('[data-demo]').forEach(function (b) {
            b.addEventListener('click', function () { applyDemo(b.dataset.demo); });
        });
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
