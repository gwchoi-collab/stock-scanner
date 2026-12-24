# ---------------------------------------------------------
# 결과 출력 및 종목 선택 시 차트 표시 (모바일 터치 완벽 지원)
# ---------------------------------------------------------
if st.session_state['scan_results'] is not None:
    result_df = st.session_state['scan_results']

    if not result_df.empty:
        st.success(f"✅ 총 {len(result_df)}개 종목이 포착되었습니다.")

        # 1. 모바일 터치용 드롭다운 메뉴 추가
        stock_options = ["▼ 차트를 볼 종목을 선택하세요 (터치)"] + [
            f"{row['종목명']} ({row['종목코드']}) - {row['현재가']:,}원"
            for _, row in result_df.iterrows()
        ]
        selected_option = st.selectbox("📱 모바일 간편 종목 선택", stock_options)

        # 2. PC/태블릿용 표 행 클릭 (기존 기능 유지)
        event = st.dataframe(
            result_df,
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row"
        )

        csv_data = result_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
        st.download_button(
            label="📥 검색 결과 엑셀(CSV) 다운로드",
            data=csv_data,
            file_name=f"stock_scan_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

        # 선택된 종목 판별 (드롭다운 우선, 없으면 표 행 클릭 확인)
        sel_code = None
        sel_name = None

        if selected_option != stock_options[0]:
            # 드롭다운에서 선택한 인덱스 추출
            sel_idx = stock_options.index(selected_option) - 1
            sel_code = result_df.iloc[sel_idx]['종목코드']
            sel_name = result_df.iloc[sel_idx]['종목명']
        elif event.selection.rows:
            # 표에서 행을 클릭한 경우
            sel_idx = event.selection.rows[0]
            sel_code = result_df.iloc[sel_idx]['종목코드']
            sel_name = result_df.iloc[sel_idx]['종목명']

        # 종목이 선택되었을 때 차트 출력
        if sel_code and sel_name:
            st.divider()
            st.subheader(f"📊 {sel_name} ({sel_code}) 차트")

            with st.spinner("차트 데이터를 불러오는 중입니다..."):
                df_chart_raw = get_chart_data(sel_code)

            if df_chart_raw is not None and not df_chart_raw.empty:
                # 모바일에서도 탭 터치가 쉽도록 구성
                tab1, tab2, tab3, tab4 = st.tabs(["일봉", "주봉", "월봉", "년봉"])

                # 모바일에서 차트가 실수로 드래그/줌 되어 불편하지 않도록 staticPlot 또는 기본 줌 설정
                config = {'displayModeBar': False}

                with tab1:
                    st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "일봉", sel_name, sel_code), use_container_width=True, config=config)
                with tab2:
                    st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "주봉", sel_name, sel_code), use_container_width=True, config=config)
                with tab3:
                    st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "월봉", sel_name, sel_code), use_container_width=True, config=config)
                with tab4:
                    st.plotly_chart(plot_candlestick_with_ma(df_chart_raw, "년봉", sel_name, sel_code), use_container_width=True, config=config)
            else:
                st.error("차트 데이터를 불러오지 못했습니다.")
    else:
        st.warning("조건에 일치하는 종목이 없습니다. 왼쪽 사이드바에서 조건을 조정해 보세요.")
